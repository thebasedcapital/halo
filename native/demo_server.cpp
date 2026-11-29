#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <netinet/in.h>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

std::string halo_demo_compare_json(const std::vector<std::pair<std::string, std::vector<unsigned char>>>& files);

namespace fs = std::filesystem;

namespace {

constexpr const char* kHost = "0.0.0.0";
constexpr int kDefaultPort = 8080;
constexpr std::size_t kMaxContentLength = 60ull * 1024ull * 1024ull;

std::vector<unsigned char> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("not found");
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(in), {});
}

std::string content_type(const fs::path& path) {
    const auto ext = path.extension().string();
    if (ext == ".html") return "text/html; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".js") return "application/javascript";
    if (ext == ".json") return "application/json";
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".pdf") return "application/pdf";
    return "application/octet-stream";
}

std::string url_decode(std::string s) {
    std::string out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            const std::string hex = s.substr(i + 1, 2);
            char* end = nullptr;
            long v = std::strtol(hex.c_str(), &end, 16);
            if (end && *end == '\0') {
                out.push_back(static_cast<char>(v));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

void send_all(int fd, const std::string& data) {
    const char* p = data.data();
    std::size_t left = data.size();
    while (left > 0) {
        ssize_t n = send(fd, p, left, MSG_NOSIGNAL);
        if (n <= 0) return;
        p += n;
        left -= static_cast<std::size_t>(n);
    }
}

void send_response(int fd, int code, const std::string& label, const std::string& type, const std::vector<unsigned char>& body) {
    std::ostringstream head;
    head << "HTTP/1.1 " << code << " " << label << "\r\n"
         << "Content-Type: " << type << "\r\n"
         << "Content-Length: " << body.size() << "\r\n"
         << "Cache-Control: no-store\r\n"
         << "Connection: close\r\n\r\n";
    send_all(fd, head.str());
    if (!body.empty()) send(fd, body.data(), body.size(), MSG_NOSIGNAL);
}

void send_text(int fd, int code, const std::string& label, const std::string& type, const std::string& body) {
    send_response(fd, code, label, type, std::vector<unsigned char>(body.begin(), body.end()));
}

void send_error(int fd, int code, const std::string& label, const std::string& message) {
    send_text(fd, code, label, "application/json", "{\"error\":\"" + message + "\"}");
}

std::optional<std::string> header_value(const std::map<std::string, std::string>& headers, const std::string& key) {
    auto it = headers.find(key);
    if (it == headers.end()) return std::nullopt;
    return it->second;
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(std::string s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    const auto b = s.find_last_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return s.substr(a, b - a + 1);
}

std::string multipart_boundary(const std::string& content_type) {
    const std::string key = "boundary=";
    auto pos = content_type.find(key);
    if (pos == std::string::npos) return "";
    std::string b = content_type.substr(pos + key.size());
    auto semi = b.find(';');
    if (semi != std::string::npos) b.resize(semi);
    b = trim(b);
    if (b.size() >= 2 && b.front() == '"' && b.back() == '"') b = b.substr(1, b.size() - 2);
    return b;
}

std::string disposition_param(const std::string& disposition, const std::string& key) {
    const std::string needle = key + "=\"";
    auto pos = disposition.find(needle);
    if (pos == std::string::npos) return "";
    pos += needle.size();
    auto end = disposition.find('"', pos);
    return end == std::string::npos ? "" : disposition.substr(pos, end - pos);
}

std::vector<std::pair<std::string, std::vector<unsigned char>>> parse_multipart(const std::string& body, const std::string& boundary) {
    std::vector<std::pair<std::string, std::vector<unsigned char>>> files;
    const std::string marker = "--" + boundary;
    std::size_t pos = 0;
    while (true) {
        pos = body.find(marker, pos);
        if (pos == std::string::npos) break;
        pos += marker.size();
        if (body.compare(pos, 2, "--") == 0) break;
        if (body.compare(pos, 2, "\r\n") == 0) pos += 2;
        auto header_end = body.find("\r\n\r\n", pos);
        if (header_end == std::string::npos) break;
        std::string headers_blob = body.substr(pos, header_end - pos);
        std::map<std::string, std::string> part_headers;
        std::istringstream hs(headers_blob);
        std::string line;
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto colon = line.find(':');
            if (colon != std::string::npos) part_headers[lower(line.substr(0, colon))] = trim(line.substr(colon + 1));
        }
        auto data_start = header_end + 4;
        auto next = body.find("\r\n" + marker, data_start);
        if (next == std::string::npos) break;
        std::string disposition = part_headers["content-disposition"];
        if (disposition_param(disposition, "name") == "files") {
            std::string filename = disposition_param(disposition, "filename");
            if (!filename.empty()) {
                std::vector<unsigned char> data(body.begin() + static_cast<std::ptrdiff_t>(data_start),
                                                body.begin() + static_cast<std::ptrdiff_t>(next));
                files.push_back({filename, data});
            }
        }
        pos = next + 2;
    }
    return files;
}

void handle_client(int fd, fs::path project_root) {
    try {
        std::string request;
        std::array<char, 8192> buf{};
        while (request.find("\r\n\r\n") == std::string::npos) {
            ssize_t n = recv(fd, buf.data(), buf.size(), 0);
            if (n <= 0) return;
            request.append(buf.data(), static_cast<std::size_t>(n));
            if (request.size() > kMaxContentLength + 16384) {
                send_error(fd, 400, "Bad Request", "upload too large");
                return;
            }
        }
        const auto head_end = request.find("\r\n\r\n");
        std::istringstream head(request.substr(0, head_end));
        std::string method;
        std::string target;
        std::string version;
        head >> method >> target >> version;
        std::map<std::string, std::string> headers;
        std::string line;
        std::getline(head, line);
        while (std::getline(head, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto colon = line.find(':');
            if (colon != std::string::npos) headers[lower(line.substr(0, colon))] = trim(line.substr(colon + 1));
        }
        const auto q = target.find('?');
        if (q != std::string::npos) target.resize(q);

        if (method == "GET") {
            fs::path file;
            auto asset = [&](const fs::path& root, const std::string& rel) -> std::optional<fs::path> {
                const auto base = fs::weakly_canonical(root);
                const auto canon = fs::weakly_canonical(root / url_decode(rel));
                const auto base_s = base.string();
                const auto canon_s = canon.string();
                if (canon_s != base_s && canon_s.rfind(base_s + "/", 0) != 0) return std::nullopt;
                return canon;
            };
            if (target == "/" || target == "/index.html") {
                file = project_root / "demo" / "static" / "index.html";
            } else if (target.rfind("/static/", 0) == 0) {
                if (auto p = asset(project_root / "demo" / "static", target.substr(8))) file = *p;
                else { send_error(fd, 404, "Not Found", "not found"); return; }
            } else if (target.rfind("/site/", 0) == 0) {
                if (auto p = asset(project_root / "site", target.substr(6))) file = *p;
                else { send_error(fd, 404, "Not Found", "not found"); return; }
            } else if (target.rfind("/paper/", 0) == 0) {
                if (auto p = asset(project_root / "paper", target.substr(7))) file = *p;
                else { send_error(fd, 404, "Not Found", "not found"); return; }
            } else {
                send_error(fd, 404, "Not Found", "not found");
                return;
            }
            const auto bytes = read_file(file);
            send_response(fd, 200, "OK", content_type(file), bytes);
            return;
        }

        if (method != "POST" || target != "/api/compare") {
            send_error(fd, 404, "Not Found", "not found");
            return;
        }
        auto len_header = header_value(headers, "content-length");
        std::size_t content_length = len_header ? std::stoull(*len_header) : 0;
        if (content_length > kMaxContentLength) {
            send_error(fd, 400, "Bad Request", "upload too large");
            return;
        }
        auto type_header = header_value(headers, "content-type").value_or("");
        if (lower(type_header).find("multipart/form-data") == std::string::npos) {
            send_error(fd, 400, "Bad Request", "expected multipart/form-data");
            return;
        }
        std::string body = request.substr(head_end + 4);
        while (body.size() < content_length) {
            ssize_t n = recv(fd, buf.data(), std::min(buf.size(), content_length - body.size()), 0);
            if (n <= 0) break;
            body.append(buf.data(), static_cast<std::size_t>(n));
        }
        auto boundary = multipart_boundary(type_header);
        auto files = parse_multipart(body, boundary);
        std::string json = halo_demo_compare_json(files);
        send_text(fd, 200, "OK", "application/json", json);
    } catch (const std::exception& exc) {
        send_error(fd, 400, "Bad Request", exc.what());
    }
}

fs::path project_root_from_argv0(char* argv0) {
    fs::path self = fs::absolute(argv0);
    fs::path dir = self.parent_path();
    if (fs::exists(dir / "demo" / "static" / "index.html")) return dir;
    if (fs::exists(dir.parent_path() / "demo" / "static" / "index.html")) return dir.parent_path();
    return fs::current_path();
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    std::signal(SIGPIPE, SIG_IGN);
    fs::path project_root = project_root_from_argv0(argv[0]);
    int port = kDefaultPort;
    if (const char* env_port = std::getenv("HALO_DEMO_PORT")) {
        port = std::stoi(env_port);
        if (port <= 0 || port > 65535) {
            std::cerr << "demo_server: invalid HALO_DEMO_PORT\n";
            return 2;
        }
    }
    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        std::cerr << "demo_server: socket failed: " << std::strerror(errno) << "\n";
        return 1;
    }
    int yes = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "demo_server: bind " << kHost << ":" << port << " failed: " << std::strerror(errno) << "\n";
        close(server_fd);
        return 1;
    }
    if (listen(server_fd, 64) != 0) {
        std::cerr << "demo_server: listen failed: " << std::strerror(errno) << "\n";
        close(server_fd);
        return 1;
    }
    std::cout << "HALO demo serving on http://" << kHost << ":" << port << "\n";
    std::cout << "LAN:  http://192.168.4.50:" << port << "\n";
    std::cout << "Tailscale: expose with tailscale --socket=/tmp/tailscaled.sock serve --bg " << port << "\n";
    while (true) {
        int client = accept(server_fd, nullptr, nullptr);
        if (client < 0) {
            if (errno == EINTR) continue;
            break;
        }
        std::thread([client, project_root]() {
            handle_client(client, project_root);
            close(client);
        }).detach();
    }
    close(server_fd);
    return 0;
}
