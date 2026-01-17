#pragma once

// Stub out AMX builtins that NVCC doesn't understand
#ifdef __NVCC__
#define __builtin_ia32_ldtilecfg(x) ((void)0)
#define __builtin_ia32_sttilecfg(x) ((void)0)
#define __builtin_ia32_tilerelease() ((void)0)
#define __builtin_ia32_tilezero(x) ((void)0)
#define __builtin_ia32_tileloadd64(x,y,z) ((void)0)
#define __builtin_ia32_tilestored64(x,y,z) ((void)0)
#define __builtin_ia32_tdpbssd(x,y,z) ((void)0)
#define __builtin_ia32_tdpbsud(x,y,z) ((void)0)
#define __builtin_ia32_tdpbusd(x,y,z) ((void)0)
#define __builtin_ia32_tdpbuud(x,y,z) ((void)0)
#define __builtin_ia32_tdpbf16ps(x,y,z) ((void)0)
#endif
