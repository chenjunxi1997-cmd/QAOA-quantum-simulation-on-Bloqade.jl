include("noise.jl")
using Test
verifylock("GRID")
verifylock("NOISE")
const Kry=Base.require(Base.PkgId(Base.UUID("0b1a1467-8014-51b9-945f-bf0ae24f4b77"),"KrylovKit"))
# Direct evaluation in the n-basis, complex laboratory drives, no rotating-frame identity.
function independent(g,p,mode,k,q,sigma,r)
    n=g.n
    h=durations(g,p,mode,k)
    if r==0
        J=coupling(g.x+sigma*randn(MersenneTwister(g.seed+8000),3,n))
        nominal=J;gain=1.;delta=0.;u=ones(n,6)
    else
        rng=MersenneTwister(UInt32[g.seed+9000+r,g.seed])
        gain=1+.01randn(rng);delta=.03randn(rng)
        J=coupling(g.x+.08randn(rng,3,n));nominal=g.J
        u=rand(rng,n,6)
    end
    b=[Float64((z>>(j-1))&1) for z=0:2^n-1,j=1:n]
    d=2vec(sum((b*J).*b,dims=2))-2b*vec(sum(nominal,dims=2))
    cut=2vec(sum((b*g.W).*(1 .- b),dims=2))/sum(g.W)
    @test maximum(abs.(cut-g.C))<1e-10
    function apply(v,t,z)
        function H(x)
            w=d.*x
            for j=1:n
                a=1<<(j-1)
                @inbounds for base=1:2a:length(w),i=base:base+a-1
                    w[i]+=conj(z)*x[i+a]
                    w[i+a]+=z*x[i]
                end
            end
            w
        end
        outvec,info=Kry.exponentiate(H,-im*t,v;ishermitian=true,krylovdim=40,tol=1e-11)
        @assert info.converged==1
        outvec
    end
    flips(j,t)=(-1.) .^ (b*Int.(u[:,j].<(1-exp(-t/20))/2))
    v=zeros(ComplexF64,2^n);v[1]=1.
    v=flips(1,.1).*apply(v,.1,2.5π*im*gain)
    for j=1:p
        z=7.85gain*cis(j==1 ? 0. : q*π/4+delta)
        v=flips(j+1,h.a[j]+h.b[j]).*apply(v.*cis.(-h.a[j].*d),h.b[j],z)
    end
    dot(abs2.(v),cut)
end
@testset "direct n-basis and phase checks" begin
    exact=Dict((parse(Int,t[1]),parse(Float64,t[4]),parse(Int,t[5]),parse(Int,t[6]),parse(Int,t[7]),t[8])=>parse(Float64,t[9]) for t in rows("grid"))
    noisy=Dict((parse(Int,t[1]),parse(Int,t[2]),parse(Int,t[3]),parse(Int,t[4]),t[5],parse(Int,t[6]))=>parse(Float64,t[7]) for t in rows("noise"))
    errors=Float64[];errn=Float64[];err0=Float64[]
    for g in graphs()
        g.seed%100==0 || continue
        println(g.seed);flush(stdout)
        cases=g.n==12 ? [(5,"cap",6,1,.08),(3,"fixed",1,3,.16),(5,"fixed",5,4,0.)] : [(3,"fixed",3,4,0.)]
        for (p,mode,k,q,sig) in cases
            w=independent(g,p,mode,k,q,sig,0)
            push!(errors,abs(w-exact[g.seed,sig,q,k,p,mode]))
        end
        g.n==12 || continue
        m=realization(g,1;clean=true)
        for q in (0,4),p in (3,5),mode in ("cap","fixed"),k=1:8
            f=noisevalue(g,m,durations(g,p,mode,k),q)
            push!(err0,abs(f-exact[g.seed,0.,q,k,p,mode]))
        end
        for (p,mode,k,q,r) in [(3,"cap",3,0,1),(5,"fixed",7,4,21)]
            push!(errn,abs(independent(g,p,mode,k,q,0.,r)-noisy[g.seed,r,q,p,mode,k]))
        end
    end
    @show length(errors) maximum(errors) length(errn) maximum(errn) length(err0) maximum(err0)
    @test length(errors)==10 && maximum(errors)<1e-9
    @test length(errn)==4 && maximum(errn)<1e-9
    @test length(err0)==128 && maximum(err0)<1e-10
end
