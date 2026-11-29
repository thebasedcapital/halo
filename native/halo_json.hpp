#pragma once

// HALO's JSON value. Objects are ordered lexicographically because serialized
// metadata is part of archive hash and signature contracts.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <bit>
#include "halo_json_numbers.hpp"
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <istream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace halo {
class json {
public:
    using object_t = std::map<std::string, json, std::less<>>;
    using array_t = std::vector<json>;
    using string_t = std::string;
    using size_type = std::size_t;
    enum class error_handler_t { strict, replace, ignore };
    struct exception : std::runtime_error { int id; exception(int n, const std::string& s) : std::runtime_error(s), id(n) {} };
    struct parse_error : exception { std::size_t byte; parse_error(std::size_t b, const std::string& s) : exception(101,s), byte(b) {} };
    struct type_error : exception { explicit type_error(const std::string& s) : exception(302,s) {} };
    struct out_of_range : exception { explicit out_of_range(const std::string& s) : exception(403,s) {} };
private:
    struct discarded_t { bool operator==(const discarded_t&) const = default; };
    using storage = std::variant<std::nullptr_t, object_t, array_t, string_t, bool, std::int64_t, std::uint64_t, double, discarded_t>;
    storage data_ = nullptr;
    template<class T> static constexpr bool map_like = requires { typename T::mapped_type; typename T::key_type; };
    template<class T> static constexpr bool sequence_like = requires(T t) { typename T::value_type; t.begin(); t.end(); } && !std::is_convertible_v<T,std::string_view> && !map_like<T>;
    [[noreturn]] static void wrong() { throw type_error("incompatible JSON value type"); }
public:
    json() = default;
    json(std::nullptr_t) noexcept {}
    json(bool v) : data_(v) {}
    template<std::signed_integral T> requires (!std::same_as<T,bool>) json(T v) : data_(std::int64_t(v)) {}
    template<std::unsigned_integral T> requires (!std::same_as<T,bool>) json(T v) : data_(std::uint64_t(v)) {}
    template<std::floating_point T> json(T v) : data_(double(v)) {}
    json(const char* s) : data_(std::string(s)) {}
    json(std::string s) : data_(std::move(s)) {}
    json(std::string_view s) : data_(std::string(s)) {}
    json(array_t v) : data_(std::move(v)) {}
    json(object_t v) : data_(std::move(v)) {}
    template<class T> requires (map_like<T>) json(const T& v) : data_(object_t{}) { for (const auto& [k,x] : v) std::get<object_t>(data_).emplace(k,json(x)); }
    template<class T> requires (sequence_like<T> && !std::same_as<T,json> && !std::same_as<T,array_t>) json(const T& v) : data_(array_t{}) { auto& a = std::get<array_t>(data_); if constexpr (requires { v.size(); }) a.reserve(v.size()); for (const auto& x : v) a.emplace_back(x); }
    json(std::initializer_list<json> init) {
        bool obj = std::all_of(init.begin(), init.end(), [](const json& v) { return v.is_array() && v.size()==2 && v[0].is_string(); });
        if (obj) { data_=object_t{}; for (const auto& v:init) std::get<object_t>(data_).emplace(v[0].get<string_t>(),v[1]); }
        else data_=array_t(init);
    }
    static json array(std::initializer_list<json> v = {}) { return json(array_t(v)); }
    static json object(std::initializer_list<json> v = {}) { json j(v); if (!j.is_object()) wrong(); return j; }
    bool is_null() const noexcept { return data_.index()==0; }
    bool is_object() const noexcept { return data_.index()==1; }
    bool is_array() const noexcept { return data_.index()==2; }
    bool is_string() const noexcept { return data_.index()==3; }
    bool is_boolean() const noexcept { return data_.index()==4; }
    bool is_number_integer() const noexcept { return data_.index()==5 || data_.index()==6; }
    bool is_number_unsigned() const noexcept { return data_.index()==6; }
    bool is_number_float() const noexcept { return data_.index()==7; }
    bool is_number() const noexcept { return is_number_integer() || is_number_float(); }
    bool is_discarded() const noexcept { return data_.index()==8; }
    bool is_primitive() const noexcept { return !is_object() && !is_array(); }
    std::size_t size() const noexcept { if(is_object()) return std::get<object_t>(data_).size(); if(is_array()) return std::get<array_t>(data_).size(); return is_null() || is_discarded() ? 0 : 1; }
    bool empty() const noexcept { return size()==0; }
    bool contains(std::string_view key) const { return is_object() && std::get<object_t>(data_).contains(key); }
    std::size_t count(std::string_view key) const { return contains(key); }
    json& operator[](std::string_view key) {
        if (is_null()) data_ = object_t{};
        if (!is_object()) wrong();
        auto& object = std::get<object_t>(data_);
        auto found = object.lower_bound(key);
        if (found != object.end() && found->first == key) return found->second;
        return object.emplace_hint(found, std::string(key), json())->second;
    }
    const json& operator[](std::string_view key) const { return at(key); }
    json& operator[](const char* key) { return (*this)[std::string_view(key)]; }
    const json& operator[](const char* key) const { return at(std::string_view(key)); }
    json& operator[](std::size_t i) { if(is_null()) data_=array_t{}; if(!is_array()) wrong(); auto& a=std::get<array_t>(data_); if(i>=a.size()) a.resize(i+1); return a[i]; }
    const json& operator[](std::size_t i) const { return at(i); }
    template<std::integral T> json& operator[](T i) { return (*this)[std::size_t(i)]; }
    template<std::integral T> const json& operator[](T i) const { return at(std::size_t(i)); }
    json& at(std::string_view key) { if(!is_object()) wrong(); auto& o=std::get<object_t>(data_); auto i=o.find(key); if(i==o.end()) throw out_of_range("JSON object key not found: "+std::string(key)); return i->second; }
    const json& at(std::string_view key) const { return const_cast<json*>(this)->at(key); }
    json& at(std::size_t i) { if(!is_array()) wrong(); auto& a=std::get<array_t>(data_); if(i>=a.size()) throw out_of_range("JSON array index out of range"); return a[i]; }
    const json& at(std::size_t i) const { return const_cast<json*>(this)->at(i); }
    template<class T> T get() const {
        if constexpr (std::same_as<T,json>) return *this;
        else if constexpr (std::same_as<T,string_t>) { if(!is_string()) wrong(); return std::get<string_t>(data_); }
        else if constexpr (std::same_as<T,bool>) { if(!is_boolean()) wrong(); return std::get<bool>(data_); }
        else if constexpr (std::is_arithmetic_v<T>) { if(auto p=std::get_if<std::int64_t>(&data_)) return static_cast<T>(*p); if(auto p=std::get_if<std::uint64_t>(&data_)) return static_cast<T>(*p); if(auto p=std::get_if<double>(&data_)) return static_cast<T>(*p); wrong(); }
        else if constexpr (map_like<T>) { if(!is_object()) wrong(); T out; for(const auto& [k,v]:std::get<object_t>(data_)) out.emplace(k,v.template get<typename T::mapped_type>()); return out; }
        else if constexpr (sequence_like<T>) { if(!is_array()) wrong(); T out; for(const auto& v:std::get<array_t>(data_)) { if constexpr (requires { out.push_back(v.template get<typename T::value_type>()); }) out.push_back(v.template get<typename T::value_type>()); else out.insert(v.template get<typename T::value_type>()); } return out; }
        else static_assert(sizeof(T)==0,"unsupported JSON conversion");
    }
    template<class T> T get_ref() { using U=std::remove_cvref_t<T>; if(auto p=std::get_if<U>(&data_)) return *p; wrong(); }
    template<class T> T get_ref() const { using U=std::remove_cvref_t<T>; if(auto p=std::get_if<U>(&data_)) return *p; wrong(); }
    template<class T> requires (!std::same_as<T,json> && (std::is_arithmetic_v<T> || std::same_as<T,string_t> || map_like<T> || sequence_like<T>)) operator T() const { return get<T>(); }
    template<class T> T value(std::string_view key, const T& fallback) const { if(!is_object()) wrong(); const auto& o=std::get<object_t>(data_); auto it=o.find(key); return it==o.end() ? fallback : it->second.template get<T>(); }
    string_t value(std::string_view key, const char* fallback) const { return value(key,string_t(fallback)); }
    void push_back(json v) { if(is_null()) data_=array_t{}; if(!is_array()) wrong(); std::get<array_t>(data_).push_back(std::move(v)); }
    template<class... T> json& emplace_back(T&&... v) { if(is_null()) data_=array_t{}; if(!is_array()) wrong(); return std::get<array_t>(data_).emplace_back(std::forward<T>(v)...); }
    json& front() { if(empty()) throw out_of_range("empty JSON value"); if(is_array()) return std::get<array_t>(data_).front(); if(is_object()) return std::get<object_t>(data_).begin()->second; return *this; }
    const json& front() const { return const_cast<json*>(this)->front(); }
    json& back() { if(empty()) throw out_of_range("empty JSON value"); if(is_array()) return std::get<array_t>(data_).back(); if(is_object()) return std::get<object_t>(data_).rbegin()->second; return *this; }
    const json& back() const { return const_cast<json*>(this)->back(); }
    void clear() { if(is_object()) std::get<object_t>(data_).clear(); else if(is_array()) std::get<array_t>(data_).clear(); else if(is_string()) std::get<string_t>(data_).clear(); else if(is_boolean()) data_=false; else if(is_number_float()) data_=0.0; else if(is_number_unsigned()) data_=std::uint64_t(0); else if(is_number_integer()) data_=std::int64_t(0); }

    template<bool Const> class iter {
        friend class json;
        template<bool> friend class iter;
        using owner_t = std::conditional_t<Const,const json,json>;
        using obj_iter = std::conditional_t<Const,object_t::const_iterator,object_t::iterator>;
        owner_t* owner_=nullptr;
        std::ptrdiff_t index_=0;
        obj_iter object_{};
        iter(owner_t* o,bool end) : owner_(o), index_(end ? std::ptrdiff_t(o->size()) : 0) { if(o->is_object()) object_=end ? std::get<object_t>(o->data_).end() : std::get<object_t>(o->data_).begin(); }
    public:
        using iterator_category=std::random_access_iterator_tag;
        using value_type=json;
        using difference_type=std::ptrdiff_t;
        using reference=std::conditional_t<Const,const json&,json&>;
        using pointer=std::conditional_t<Const,const json*,json*>;
        iter()=default;
        template<bool C=Const> requires C iter(const iter<false>& x) : owner_(x.owner_),index_(x.index_),object_(x.object_) {}
        reference operator*() const { if(owner_->is_object()) return object_->second; if(owner_->is_array()) return std::get<array_t>(owner_->data_)[index_]; return *owner_; }
        pointer operator->() const { return &**this; }
        iter& operator++() { if(owner_->is_object()) ++object_; ++index_; return *this; }
        iter operator++(int) { auto c=*this; ++*this; return c; }
        iter& operator--() { if(owner_->is_object()) --object_; --index_; return *this; }
        iter operator--(int) { auto c=*this; --*this; return c; }
        iter& operator+=(difference_type n) { if(owner_->is_object()) std::advance(object_,n); index_+=n; return *this; }
        iter& operator-=(difference_type n) { return *this+=-n; }
        iter operator+(difference_type n) const { auto c=*this; return c+=n; }
        friend iter operator+(difference_type n,iter i) { return i+n; }
        iter operator-(difference_type n) const { auto c=*this; return c-=n; }
        difference_type operator-(const iter& x) const { return index_-x.index_; }
        reference operator[](difference_type n) const { return *(*this+n); }
        bool operator==(const iter& x) const { if(owner_!=x.owner_) return false; if(owner_ && owner_->is_object()) return object_==x.object_; return index_==x.index_; }
        auto operator<=>(const iter& x) const { return index_<=>x.index_; }
        const std::string& key() const { if(!owner_->is_object()) wrong(); return object_->first; }
        reference value() const { return **this; }
    };
    using iterator=iter<false>;
    using const_iterator=iter<true>;
    iterator begin() { return iterator(this,false); } iterator end() { return iterator(this,true); }
    const_iterator begin() const { return const_iterator(this,false); } const_iterator end() const { return const_iterator(this,true); }
    const_iterator cbegin() const { return begin(); } const_iterator cend() const { return end(); }
    iterator find(std::string_view k) { auto i=end(); if(is_object()) i.object_=std::get<object_t>(data_).find(k); return i; }
    const_iterator find(std::string_view k) const { auto i=end(); if(is_object()) i.object_=std::get<object_t>(data_).find(k); return i; }
    std::size_t erase(std::string_view k) { if(!is_object()) wrong(); auto& o=std::get<object_t>(data_); auto i=o.find(k); if(i==o.end()) return 0; o.erase(i); return 1; }
    iterator erase(iterator i) { if(is_object()) { i.object_=std::get<object_t>(data_).erase(i.object_); return i; } if(is_array()) { std::get<array_t>(data_).erase(std::get<array_t>(data_).begin()+i.index_); return i; } wrong(); }
    template<bool Const> struct item { const std::string& first; std::conditional_t<Const,const json&,json&> second; const std::string& key() const { return first; } auto& value() const { return second; } };
    template<bool Const> struct item_iter {
        iter<Const> it;
        std::size_t index = 0;
        mutable std::string index_key{};
        item<Const> operator*() const {
            if (it.owner_->is_object()) return {it.key(), *it};
            if (it.owner_->is_array()) index_key = std::to_string(index);
            return {index_key, *it};
        }
        item_iter& operator++() { ++it; ++index; return *this; }
        bool operator==(const item_iter& x) const { return it==x.it; }
    };
    template<bool Const> struct item_range { std::conditional_t<Const,const json*,json*> owner; auto begin() const { return item_iter<Const>{owner->begin(),0}; } auto end() const { return item_iter<Const>{owner->end(),owner->size()}; } };
    auto items() { return item_range<false>{this}; } auto items() const { return item_range<true>{this}; }
    friend bool operator==(const json& a,const json& b) { if(a.is_number() && b.is_number()) { if(a.is_number_float() || b.is_number_float()) return a.get<double>()==b.get<double>(); if(a.is_number_unsigned() && !b.is_number_unsigned()) return b.get<std::int64_t>()>=0 && a.get<std::uint64_t>()==b.get<std::uint64_t>(); if(!a.is_number_unsigned() && b.is_number_unsigned()) return a.get<std::int64_t>()>=0 && a.get<std::uint64_t>()==b.get<std::uint64_t>(); } return a.data_==b.data_; }
    template<class T> requires (!std::same_as<std::remove_cvref_t<T>,json> && std::constructible_from<json,T>) friend bool operator==(const json& a,const T& b) { return a==json(b); }
    template<class T> requires (!std::same_as<std::remove_cvref_t<T>,json> && std::constructible_from<json,T>) friend bool operator==(const T& a,const json& b) { return json(a)==b; }

private:
    static void utf8(std::string& s,std::uint32_t cp) { if(cp<0x80) s+=char(cp); else if(cp<0x800) { s+=char(0xc0|(cp>>6)); s+=char(0x80|(cp&63)); } else if(cp<0x10000) { s+=char(0xe0|(cp>>12)); s+=char(0x80|((cp>>6)&63)); s+=char(0x80|(cp&63)); } else { s+=char(0xf0|(cp>>18)); s+=char(0x80|((cp>>12)&63)); s+=char(0x80|((cp>>6)&63)); s+=char(0x80|(cp&63)); } }
    // Return the maximal valid prefix length on malformed input. A bad
    // continuation is reconsidered as the start of the next sequence.
    static bool codepoint(std::string_view s,std::size_t& i,std::uint32_t& cp) {
        auto start=i; unsigned c=static_cast<unsigned char>(s[i++]); cp=c;
        if(c<128) return true;
        unsigned n= c>=0xc2 && c<=0xdf ? 2 : c>=0xe0 && c<=0xef ? 3 : c>=0xf0 && c<=0xf4 ? 4 : 0;
        if(!n) return false;
        cp=c&((1u<<(7-n))-1);
        for(unsigned k=1;k<n;++k) {
            if(i==s.size()) return false;
            unsigned d=static_cast<unsigned char>(s[i]);
            if(d<0x80 || d>0xbf || (k==1 && ((c==0xe0 && d<0xa0)||(c==0xed && d>0x9f)||(c==0xf0 && d<0x90)||(c==0xf4 && d>0x8f)))) return false;
            ++i; cp=(cp<<6)|(d&63);
        }
        return i-start==n;
    }
    static void hex4(std::string& out,unsigned cp) { constexpr char h[]="0123456789abcdef"; out+="\\u"; for(int k=12;k>=0;k-=4) out+=h[(cp>>k)&15]; }
    static void quote(std::string& out,std::string_view s,bool ascii,error_handler_t errors) {
        out+='"';
        for(std::size_t i=0;i<s.size();) {
            auto start=i; std::uint32_t cp;
            if(!codepoint(s,i,cp)) { if(errors==error_handler_t::strict) throw type_error("invalid UTF-8 byte in JSON string"); if(errors==error_handler_t::ignore) continue; cp=0xfffd; }
            switch(cp) { case '"': out+="\\\""; break; case '\\': out+="\\\\"; break; case '\b': out+="\\b"; break; case '\f': out+="\\f"; break; case '\n': out+="\\n"; break; case '\r': out+="\\r"; break; case '\t': out+="\\t"; break;
            default: if(cp<32 || (ascii && cp>=127)) { if(cp>0xffff) { cp-=0x10000; hex4(out,0xd800+(cp>>10)); hex4(out,0xdc00+(cp&1023)); } else hex4(out,cp); } else if(cp==0xfffd && (i-start!=3 || s.substr(start,3)!="\xef\xbf\xbd")) utf8(out,cp); else out.append(s.substr(start,i-start)); }
        }
        out+='"';
    }
    struct binary_fraction {
        std::uint64_t f;
        int e;
        binary_fraction normalized() const { int shift=std::countl_zero(f); return {f<<shift,e-shift}; }
        binary_fraction times(binary_fraction b) const {
            // Four 32-bit products implement a rounded 64x64 high product.
            const std::uint64_t mask=0xffffffffULL;
            auto ll=(f&mask)*(b.f&mask);
            auto hl=(f>>32)*(b.f&mask);
            auto lh=(f&mask)*(b.f>>32);
            auto hh=(f>>32)*(b.f>>32);
            auto middle=(ll>>32)+(hl&mask)+(lh&mask)+(1ULL<<31);
            return {hh+(hl>>32)+(lh>>32)+(middle>>32),e+b.e+64};
        }
    };
    // Grisu2 interval digit generation (Loitsch, PLDI 2010). The narrowed
    // interval is intentional: historical metadata depends on its decimals.
    static void decimal_digits(double value,char* digits,std::size_t& length,int& exponent) {
        auto bits=std::bit_cast<std::uint64_t>(value);
        auto fraction=bits&((1ULL<<52)-1);
        int biased=int(bits>>52);
        binary_fraction v{biased ? fraction+(1ULL<<52) : fraction,biased ? biased-1075 : -1074};
        binary_fraction upper{v.f*2+1,v.e-1};
        binary_fraction lower= fraction==0 && biased>1 ? binary_fraction{v.f*4-1,v.e-2} : binary_fraction{v.f*2-1,v.e-1};
        upper=upper.normalized();
        lower.f<<=lower.e-upper.e; lower.e=upper.e;
        v=v.normalized();
        const json_detail::decimal_power* power=nullptr;
        for(const auto& candidate:json_detail::decimal_powers) {
            if(candidate.exponent+upper.e+64>=-60) { power=&candidate; break; }
        }
        if(!power) throw out_of_range("JSON decimal exponent out of range");
        binary_fraction scale{power->significand,power->exponent};
        auto center=v.times(scale);
        auto lo=lower.times(scale);
        auto hi=upper.times(scale);
        ++lo.f; --hi.f;
        auto distance=hi.f-center.f;
        auto interval=hi.f-lo.f;
        unsigned shift=unsigned(-hi.e);
        auto unit=std::uint64_t(1)<<shift;
        auto whole=std::uint32_t(hi.f>>shift);
        auto remainder=hi.f&(unit-1);
        std::uint32_t divisor=1;
        int remaining=1;
        while(whole/divisor>=10) { divisor*=10; ++remaining; }
        exponent=-power->decimal;
        auto round=[&](std::uint64_t rest,std::uint64_t step) {
            while(rest<distance && interval-rest>=step &&
                  (rest+step<distance || distance-rest>rest+step-distance)) {
                --digits[length-1]; rest+=step;
            }
        };
        while(remaining) {
            digits[length++]=char('0'+whole/divisor);
            whole%=divisor; --remaining;
            auto rest=(std::uint64_t(whole)<<shift)+remainder;
            if(rest<=interval) { exponent+=remaining; round(rest,std::uint64_t(divisor)<<shift); return; }
            divisor/=10;
        }
        do {
            remainder*=10; interval*=10; distance*=10; --exponent;
            digits[length++]=char('0'+(remainder>>shift));
            remainder&=unit-1;
        } while(remainder>interval);
        round(remainder,unit);
    }
    static void floating(std::string& out,double d) {
        if(!std::isfinite(d)) { out+="null"; return; }
        if(d==0) { out+=std::signbit(d) ? "-0.0" : "0.0"; return; }
        char buf[32],digits[32]; std::size_t n=0; int decimal_exponent=0;
        if(std::signbit(d)) { out+='-'; d=-d; }
        decimal_digits(d,digits,n,decimal_exponent);
        int point=int(n)+decimal_exponent;
        int exponent=point-1;
        if(point>0 && point<=15) { if(point>=int(n)) { out.append(digits,n); out.append(point-n,'0'); out+=".0"; } else { out.append(digits,point); out+='.'; out.append(digits+point,n-point); } }
        else if(point<=0 && point>-4) { out+="0."; out.append(-point,'0'); out.append(digits,n); }
        else { out+=digits[0]; if(n>1) { out+='.'; out.append(digits+1,n-1); } out+='e'; out+=exponent<0 ? '-' : '+'; auto a=std::abs(exponent); if(a<10) out+='0'; auto q=std::to_chars(buf,buf+sizeof(buf),a); out.append(buf,q.ptr); }
    }
    void serialize(std::string& out,int indent,char ic,bool ascii,error_handler_t errors,int depth) const {
        auto newline=[&](int d) { if(indent>=0) { out+='\n'; out.append(std::size_t(d)*indent,ic); } };
        if(is_object()) { out+='{'; bool first=true; for(const auto& [k,v]:std::get<object_t>(data_)) { if(!first) out+=','; newline(depth+1); first=false; quote(out,k,ascii,errors); out+=indent>=0 ? ": " : ":"; v.serialize(out,indent,ic,ascii,errors,depth+1); } if(!first) newline(depth); out+='}'; }
        else if(is_array()) { out+='['; bool first=true; for(const auto& v:std::get<array_t>(data_)) { if(!first) out+=','; newline(depth+1); first=false; v.serialize(out,indent,ic,ascii,errors,depth+1); } if(!first) newline(depth); out+=']'; }
        else if(is_string()) quote(out,std::get<string_t>(data_),ascii,errors);
        else if(is_boolean()) out+=std::get<bool>(data_) ? "true" : "false";
        else if(is_number_float()) floating(out,std::get<double>(data_));
        else if(is_number_integer()) { char b[32]; auto r=is_number_unsigned() ? std::to_chars(b,b+32,std::get<std::uint64_t>(data_)) : std::to_chars(b,b+32,std::get<std::int64_t>(data_)); out.append(b,r.ptr); }
        else out+=is_discarded() ? "<discarded>" : "null";
    }
    class parser {
        std::string_view text_;
        std::size_t position_ = 0;

        [[noreturn]] void fail() const {
            throw parse_error(position_ + 1, "invalid JSON at byte " + std::to_string(position_ + 1));
        }
        void whitespace() {
            while (position_ < text_.size()) {
                const char c = text_[position_];
                if (c != ' ' && c != '\n' && c != '\r' && c != '\t') break;
                ++position_;
            }
        }
        bool take(char c) {
            if (position_ == text_.size() || text_[position_] != c) return false;
            ++position_;
            return true;
        }
        bool digit() const {
            return position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9';
        }
        unsigned hex() {
            unsigned result = 0;
            for (unsigned i = 0; i < 4; ++i) {
                if (position_ == text_.size()) fail();
                const unsigned char c = text_[position_++];
                result <<= 4;
                if (c >= '0' && c <= '9') result += c - '0';
                else if (c >= 'a' && c <= 'f') result += c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') result += c - 'A' + 10;
                else fail();
            }
            return result;
        }
        std::string string() {
            if (!take('"')) fail();
            std::string result;
            while (position_ < text_.size()) {
                const unsigned char c = text_[position_++];
                if (c == '"') return result;
                if (c < 32) fail();
                if (c == '\\') {
                    if (position_ == text_.size()) fail();
                    switch (text_[position_++]) {
                    case '"': result += '"'; break;
                    case '\\': result += '\\'; break;
                    case '/': result += '/'; break;
                    case 'b': result += '\b'; break;
                    case 'f': result += '\f'; break;
                    case 'n': result += '\n'; break;
                    case 'r': result += '\r'; break;
                    case 't': result += '\t'; break;
                    case 'u': {
                        auto cp = hex();
                        if (cp >= 0xd800 && cp <= 0xdbff) {
                            if (!take('\\') || !take('u')) fail();
                            const auto low = hex();
                            if (low < 0xdc00 || low > 0xdfff) fail();
                            cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
                        } else if (cp >= 0xdc00 && cp <= 0xdfff) fail();
                        utf8(result, cp);
                        break;
                    }
                    default: fail();
                    }
                } else if (c < 128) {
                    result += char(c);
                } else {
                    const auto start = --position_;
                    std::uint32_t cp;
                    if (!codepoint(text_, position_, cp)) fail();
                    result.append(text_.substr(start, position_ - start));
                }
            }
            fail();
        }
        json number() {
            const auto start = position_;
            const bool negative = take('-');
            if (position_ == text_.size()) fail();
            if (!take('0')) {
                if (!digit() || text_[position_] == '0') fail();
                do { ++position_; } while (digit());
            }
            bool floating_point = false;
            if (take('.')) {
                floating_point = true;
                if (!digit()) fail();
                do { ++position_; } while (digit());
            }
            if (take('e') || take('E')) {
                floating_point = true;
                if (!take('+')) take('-');
                if (!digit()) fail();
                do { ++position_; } while (digit());
            }
            const auto token = text_.substr(start, position_ - start);
            const auto end = token.data() + token.size();
            if (!floating_point) {
                if (negative) {
                    std::int64_t n;
                    if (std::from_chars(token.data(), end, n).ec == std::errc{}) return n;
                } else {
                    std::uint64_t n;
                    if (std::from_chars(token.data(), end, n).ec == std::errc{}) return n;
                }
            }
            double result;
#if !defined(_LIBCPP_VERSION)
            const auto converted = std::from_chars(token.data(), end, result);
            if (converted.ec == std::errc{}) return result;
#endif
            // from_chars reports both underflow and overflow as out_of_range
            // (and Apple libc++ deletes floating-point from_chars).
            // The historical parser accepts underflow (including signed zero).
            const std::string terminated(token);
            result = std::strtod(terminated.c_str(), nullptr);
            if (!std::isfinite(result)) throw out_of_range("JSON number overflow");
            return result;
        }
        json atom() {
            whitespace();
            if (position_ == text_.size()) fail();
            if (text_[position_] == '"') return string();
            if (take('{')) return json::object();
            if (take('[')) return json::array();
            if (text_.substr(position_, 4) == "true") { position_ += 4; return true; }
            if (text_.substr(position_, 5) == "false") { position_ += 5; return false; }
            if (text_.substr(position_, 4) == "null") { position_ += 4; return nullptr; }
            if (text_[position_] == '-' || digit()) return number();
            fail();
        }
    public:
        explicit parser(std::string_view text) : text_(text) {
            if (text_.starts_with("\xef\xbb\xbf")) position_ = 3;
        }
        json run() {
            auto result = atom();
            struct frame {
                json* node;
                bool first = true;
                bool delimiter = false;
            };
            // Stack frames hold pointers into the result, not copies of values.
            // A parent array grows only while none of its children is active.
            // Parsing needs no recursion, but destruction, dump() and comparison
            // of the result do; a nesting cap keeps hostile input (archive
            // metadata, MCP requests) from overflowing the stack there.
            std::vector<frame> stack;
            const auto open = [&](json* node) {
                if (stack.size() >= kMaxDepth) throw parse_error(position_, "JSON nesting deeper than " + std::to_string(kMaxDepth) + " levels");
                stack.push_back({node});
            };
            if (result.is_object() || result.is_array()) open(&result);
            while (!stack.empty()) {
                auto& top = stack.back();
                whitespace();
                const char close = top.node->is_object() ? '}' : ']';
                if (top.delimiter) {
                    if (take(close)) { stack.pop_back(); continue; }
                    if (!take(',')) fail();
                    top.first = false;
                    top.delimiter = false;
                    whitespace();
                } else if (top.first && take(close)) {
                    stack.pop_back();
                    continue;
                }
                json* child;
                if (top.node->is_object()) {
                    auto key = string();
                    whitespace();
                    if (!take(':')) fail();
                    auto value = atom();
                    child = &(*top.node)[key];
                    *child = std::move(value);
                } else {
                    top.node->push_back(atom());
                    child = &top.node->back();
                }
                top.delimiter = true;
                if (child->is_object() || child->is_array()) open(child);
            }
            whitespace();
            // A zero byte is an end-of-input marker in the legacy lexer.
            if (position_ != text_.size() && text_[position_] != '\0') fail();
            return result;
        }
    };
public:
    // HALO writes metadata a few levels deep; anything near this is malformed or hostile.
    static constexpr std::size_t kMaxDepth = 512;
    std::string dump(int indent=-1,char indent_char=' ',bool ensure_ascii=false,error_handler_t errors=error_handler_t::strict) const { std::string out; serialize(out,indent,indent_char,ensure_ascii,errors,0); return out; }
    static json parse(std::string_view s, std::nullptr_t = nullptr, bool allow_exceptions = true) {
        try { return parser(s).run(); }
        catch (const exception&) {
            if (allow_exceptions) throw;
            json result;
            result.data_ = discarded_t{};
            return result;
        }
    }
    template<class It> static json parse(It begin, It end, std::nullptr_t callback = nullptr, bool allow_exceptions = true) {
        if constexpr (std::contiguous_iterator<It> && sizeof(std::iter_value_t<It>) == 1) {
            return parse(std::string_view(reinterpret_cast<const char*>(std::to_address(begin)), std::size_t(end - begin)), callback, allow_exceptions);
        } else {
            const std::string text(begin, end);
            return parse(text, callback, allow_exceptions);
        }
    }
    static json parse(std::istream& in, std::nullptr_t callback = nullptr, bool allow_exceptions = true) {
        const std::string text{std::istreambuf_iterator<char>(in), {}};
        return parse(text, callback, allow_exceptions);
    }
    static bool accept(std::string_view s) { return !parse(s,nullptr,false).is_discarded(); }
    friend std::ostream& operator<<(std::ostream& out,const json& v) { auto width=out.width(); out.width(0); return out<<v.dump(width>0 ? int(width) : -1,out.fill()); }
    friend std::istream& operator>>(std::istream& in,json& v) { v=parse(in); return in; }
};
} // namespace halo
