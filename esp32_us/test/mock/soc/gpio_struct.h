#pragma once
#include <cstdint>
// Simulated GPIO register block; writes update g_level[], reads come from g_level[]
extern int g_level[64];
struct W1 { void operator=(uint32_t m){ for(int i=0;i<32;i++) if(m>>i&1) g_level[i]=1; } };
struct W0 { void operator=(uint32_t m){ for(int i=0;i<32;i++) if(m>>i&1) g_level[i]=0; } };
struct W1h { struct V { void operator=(uint32_t m){ for(int i=0;i<8;i++) if(m>>i&1) g_level[32+i]=1; } } val; };
struct W0h { struct V { void operator=(uint32_t m){ for(int i=0;i<8;i++) if(m>>i&1) g_level[32+i]=0; } } val; };
struct In0 { operator uint32_t() const { uint32_t r=0; for(int i=0;i<32;i++) if(g_level[i]) r|=1u<<i; return r; } };
struct In1 { struct V { operator uint32_t() const { uint32_t r=0; for(int i=0;i<8;i++) if(g_level[32+i]) r|=1u<<i; return r; } } val; };
struct GpioMock { W1 out_w1ts; W0 out_w1tc; W1h out1_w1ts; W0h out1_w1tc; In0 in; In1 in1; };
extern GpioMock GPIO;
