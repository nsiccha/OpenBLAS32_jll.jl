using Test, LinearAlgebra, Libdl

# Loading the LP64 provider must not replace Julia's existing ILP64 provider.
const initial_ilp64 = BLAS.lbt_get_forward("dgemm_", :ilp64)
using OpenBLAS32_jll

@testset "OpenBLAS32 initialization and BLAS forwarding" begin
    @test OpenBLAS32_jll.is_available()
    @test isfile(OpenBLAS32_jll.libopenblas_path)
    config = unsafe_string(ccall((:openblas_get_config, libopenblas), Cstring, ()))
    @test !occursin("USE64BITINT", config)
    println("OPENBLAS_CONFIG ", config)
    # Query the live forwarding pointer: BLAS.get_config() can cache its
    # result before a JLL forwards symbols directly through the C API.
    @test BLAS.lbt_get_forward("dgemm_", :lp64) ==
        Libdl.dlsym(OpenBLAS32_jll.libopenblas_handle, :dgemm_)
    @test BLAS.lbt_get_forward("dgemm_", :ilp64) == initial_ilp64

    a = [1.0 2.0; 3.0 4.0]
    b = [5.0 6.0; 7.0 8.0]
    expected = [19.0 22.0; 43.0 50.0]
    c = zeros(2, 2)
    # Exercise the trampoline after the wrapper's normal __init__, without
    # forwarding it ourselves or calling the OpenBLAS artifact directly.
    lbt = OpenBLAS32_jll.libblastrampoline_jll.libblastrampoline_handle
    ccall(Libdl.dlsym(lbt, :dgemm_), Cvoid,
          (Ref{UInt8}, Ref{UInt8}, Ref{Cint}, Ref{Cint}, Ref{Cint}, Ref{Cdouble},
           Ptr{Cdouble}, Ref{Cint}, Ptr{Cdouble}, Ref{Cint}, Ref{Cdouble}, Ptr{Cdouble}, Ref{Cint}),
          'N', 'N', 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2)
    @test c == expected
    # Call gemm explicitly for the ILP64 provider: `a * b` on 2x2 matrices uses
    # Julia's own matmul2x2! and never reaches BLAS.
    @test BLAS.gemm('N', 'N', a, b) == expected
end
