using Test
include("testgrid.jl")
const Kry=Base.require(Base.PkgId(Base.UUID("0b1a1467-8014-51b9-945f-bf0ae24f4b77"),"KrylovKit"))
function ref(v,d,drive,t,prep)
    t==0 && return v
    # Matrix-free in the original Y basis, without the S rotation trick.
    function H(u)
        w=d.*u
        @inbounds for j in eachindex(drive)
            half=1<<(j-1)
            a=drive[j]*(prep ? -im : 1.)
            for start=1:2half:length(u)
                @simd for i=start:start+half-1
                    w[i]+=a*u[i+half]
                    w[i+half]+=conj(a)*u[i]
                end
            end
        end
        w
    end
    r,info=Kry.exponentiate(H,-im*t,v;ishermitian=true,krylovdim=40,tol=1e-11)
    @assert info.converged==1
    r
end
function verify(g,tag,io)
    n=g.n
    p=tag=="gnn" ? g.p : fill(.5,n)
    z=[1.0-2*((k>>(j-1))&1) for k=0:(1<<n)-1,j=1:n]
    d=vec(sum((z*g.J).*z,dims=2))/2
    cut=0.5 .-vec(sum((z*g.W).*z,dims=2))/(2sum(g.W))
    @test maximum(abs.(cut-normcut(g.W)))<1e-11
    @test maximum(abs.(d-diagcost(g.J)))<1e-11
    phi=ref(ComplexF64.(1:length(d) .== 1),d,10 .*asin.(sqrt.(p)),.1,true)
    m=init(g.J,p)
    @test norm(m.v-phi)<1e-9
    if tag!="gnn"
        V=zeros(ComplexF64,length(d),4)
        phase!(V,m,.7,m.v)
        t=[l*π/10/15.7 for l=6:9]
        propagate!(V,m.d,m.x,t,m.buf)
        for k=1:4
            w=ref(cis.(-.7d).*phi,d,m.x,t[k],false)
            @test norm(w-V[:,k])<1e-9
        end
    end
    v=copy(phi)
    control=g.controls[tag]
    for (a,b) in eachcol(reshape(control,2,:))
        v=ref(cis.(-a.*d).*v,d-7.85z*(2p .-1),15.7 .*sqrt.(p.*(1 .-p)),b,false)
    end
    err=norm(v-forward(m,control))
    @test err<1e-9
    println(io,join((g.seed,n,tag,Q(v,cut),err),","))
    flush(io)
end
@testset "units, weighted scores, topology, pulse checks" begin
    @test length(seeds)==length(unique(seeds))==54
    for seed in seeds
        g=graph(seed)
        r=filter(x->x[1]==seed,instances)
        x=reduce(hcat,[parse.(Float64,y[10:12]) for y in r if y[6]==y[7]])
        @test all(isapprox(g.J[i,j]*norm(x[:,i]-x[:,j])^6,2π*862690/4;rtol=1e-12)
                  for i=1:g.n for j=i+1:g.n)
        @test minimum(g.J[g.W.>0])>maximum(g.J[g.W.==0])
        A=Int.(g.W.>0)
        @test minimum((I+A)^g.n)>0
        @test any(tr(A^j)>0 for j=3:2:g.n)
        @test all(h->all(x->isfinite(x)&&x>=0,h),values(g.controls))
    end
    open(out*"/krylov.csv","w") do io
        println(io,"seed,n,kind,truth,error")
        for (i,tag) in [(1,"bounded"),(7,"free"),(13,"linear"),(19,"gnn"),(25,"transfer"),(37,"gnn"),(43,"bounded")]
            verify(graph(seeds[i]),tag,io)
        end
    end
end
