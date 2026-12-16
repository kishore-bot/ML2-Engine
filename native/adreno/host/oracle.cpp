// Execute Clang-generated OpenCL C code one work-group at a time
// with CPU threads. No OpenCL driver, device detection or GPU timing.
#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
using byte = unsigned char;
using word = uint32_t;
using int4 = int __attribute__((ext_vector_type(4)));
using int2 = int __attribute__((ext_vector_type(2)));
using float2 = float __attribute__((ext_vector_type(2)));
static thread_local size_t lane;
static size_t plane, block;
static std::barrier sync_point(64);
extern "C" {
void project(const byte*, const byte*, float*, unsigned, unsigned, unsigned, const byte*, unsigned);
void activate_pack(const float*, const float*, byte*);
size_t _Z12get_group_idj(unsigned dim){return dim==1 ? plane : block;}
size_t _Z12get_local_idj(unsigned){return lane;}
void _Z7barrierj(unsigned){sync_point.arrive_and_wait();}
unsigned _Z3minjj(unsigned x,unsigned y){return std::min(x,y);}
float _Z3fmafff(float a,float b,float c){return std::fma(a,b,c);}
float _Z4fabsf(float x){return std::fabs(x);}
float _Z4rintf(float x){return std::rint(x);}
int _Z8isfinitef(float x){return std::isfinite(x);}
float _Z17convert_float_rtei(int x){return x;}
signed char _Z20convert_char_sat_rtef(float x){return std::isnan(x)?0:std::clamp(std::rint(x),-128.f,127.f);}
double _Z18convert_float2_rteDv2_i(double x){
    auto t=std::bit_cast<int2>(x);
    return std::bit_cast<double>(__builtin_convertvector(t,float2));
}
float _Z10vload_halfmPU8CLglobalKDh(size_t n, const byte* p){
    _Float16 h;
    std::memcpy(&h,p+2*n,2);
    return h;
}
// AArch64 returns this four-byte vector in a SIMD register, unlike
// the scalar register used for the same bits as an argument.
#ifdef __aarch64__
using byte4_return = byte __attribute__((ext_vector_type(4)));
#else
using byte4_return = word;
#endif
byte4_return _Z6vload4mPU8CLglobalKh(size_t n,const byte* p){
    byte4_return x;
    std::memcpy(&x,p+4*n,4);
    return x;
}
void _Z7vstore4Dv4_hmPU8CLglobalh(word x,size_t n,byte* p){std::memcpy(p+4*n,&x,4);}
int4 _Z12convert_int4Dv4_c(word x){
    using vec = signed char __attribute__((ext_vector_type(4)));
    return __builtin_convertvector(std::bit_cast<vec>(x),int4);
}
int4 _Z12convert_int4Dv4_h(word x){
    using vec = byte __attribute__((ext_vector_type(4)));
    return __builtin_convertvector(std::bit_cast<vec>(x),int4);
}
}

template<class F> void group(F f) {
    std::vector<std::jthread> workers;
    for (size_t i=0;i<64;++i) workers.emplace_back([&,i]{lane=i; f();});
}

void projection(unsigned id, std::vector<byte> w, int expected) {
    const bool small = id == 6;
    std::vector<byte> a(small?34:260,1);
    if(small) { a[0]=0; a[1]=0x3c; }
    else { a[0]=0; a[1]=0; a[2]=0x80; a[3]=0x3f; }
    for(unsigned blocks:{1u,8u,9u}){
        std::vector<byte> src, weights;
        for(unsigned i=0;i<blocks;++i) {
            src.insert(src.end(),a.begin(),a.end());
            weights.insert(weights.end(),w.begin(),w.end());
        }
        std::array<float,2> scores{};
        const float expected_row=expected*static_cast<int>(blocks);
        std::vector<byte> other(weights.size(),0);
        src.resize(2*src.size(),0);
        for(unsigned paired:{0u,1u}) {
            scores.fill(NAN);
            for (plane=0;plane<2;++plane) {
                group([&]{project(weights.data(),src.data(),scores.data(),blocks*(small?32:256),1,id,other.data(),paired);});
            }
            assert(scores[0]==expected_row && scores[1]==0);
        }
        plane=0;
    }
}

int main() {
    std::vector<byte> q5{0,0x3c,255,255,0,0};
    q5.resize(22,0x21);
    projection(6,q5,-208);
    std::vector<byte> q4{0,0x3c,0,0x38};
    q4.resize(8,0x41);q4.resize(12,0x82);q4.resize(16,0x21);q4.resize(144,0x43);
    projection(12,q4,5760);
    std::vector<byte> q6(128,0x21);
    q6.resize(192,0xe4);q6.resize(208,0xfe);q6.push_back(0);q6.push_back(0x3c);
    projection(14,q6,3328);
    std::array<float,256> g{},u{};
    std::array<byte,260> packed{};
    auto run=[&]{group([&]{activate_pack(g.data(),u.data(),packed.data());});};
    auto scale=[&]{float d;std::memcpy(&d,packed.data(),4);return d;};
    run();
    for(byte v:packed) assert(v==0);
    // For g=32 exp(-g) is too small to change 1. Verify first signed peak
    // across lanes, exact ties-to-even, and nonfinite recovery sentinel.
    g.fill(32);u[1]=-127;u[64]=127;u[2]=0.5f;u[3]=1.5f;u[4]=2.5f;
    run();
    assert(scale()==32 && packed[5]==129 && packed[68]==127);
    assert(packed[6]==0 && packed[7]==2 && packed[8]==2);
    // The resident path flattens token-major activation blocks, then
    // launches down as a separate plane per token. Deliberately reuse
    // buffers so a wrong block stride or stale result changes the answer.
    std::array<float,768> gates{}, ups{};
    std::array<byte,780> tmp{};
    std::array<float,3> output{};
    gates.fill(32);
    tmp.fill(0xaa);
    for (size_t i=0; i<256; ++i) {
        ups[i] = -127;
        ups[512+i] = 127;
    }
    for (block=0; block<3; ++block)
        group([&]{activate_pack(gates.data(), ups.data(), tmp.data());});
    block=0;
    for (plane=0; plane<3; ++plane)
        group([&]{project(q4.data(), tmp.data(), output.data(), 256, 1, 12, q4.data(), 0);});
    plane=0;
    assert(output[0]==-127.f*32*5760 && output[1]==0 && output[2]==127.f*32*5760);

    g[255]=87;
    run();
    assert(std::isnan(scale()));
}
