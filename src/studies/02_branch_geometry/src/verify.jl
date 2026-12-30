using Test,SparseArrays
include("physics.jl")
const Kry=Base.require(Base.PkgId(Base.UUID("0b1a1467-8014-51b9-945f-bf0ae24f4b77"),"KrylovKit"))
function ref(H,t,v)
    w,info=Kry.exponentiate(H,-im*t,v;ishermitian=true,tol=1e-12,krylovdim=45)
    @assert info.converged==1
    w
end
function verify(g)
    n=g.n
    L=2^n
    z=[1-2*((k>>(i-1))&1) for k=0:L-1,i=1:n]
    D=vec(sum((z*g.F).*z,dims=2))/2
    W=vec(sum((z*g.W).*z,dims=2))/2
    @test maximum(abs.(D-diagcost(g.F)))<1e-11
    X=spzeros(Float64,L,L)
    Y=spzeros(ComplexF64,L,L)
    for i=1:n
        op=sparse(1:L,((0:L-1).⊻(1<<(i-1))).+1,ones(L))
        X+=op
        Y+=-im*spdiagm(z[:,i])*op
    end
    v=ref(spdiagm(D)+(π/.4)*Y,.1,ComplexF64.(1:L .==1))
    m=model(diagcost(g.F))
    @test norm(m.v-v)<1e-10
    x=schedule(g.s)
    H=spdiagm(D)+(omega/2)*X
    for (a,b) in eachcol(reshape(x,2,:))
        v=ref(H,b,cis.(-a.*D).*v)
    end
    err=norm(v-path!(m,similar(v),x))
    @test err<1e-9
    # Verify both signs of the ideal phase slope and the common-neighbour term.
    for a in (0.3,1.7)
        t=.7π
        u=cis.(-a.*D)./sqrt(L)
        @test abs(real(dot(u,X,u))/n-chi(g.F,a))<1e-10
        w=ref(X,t/2,u)
        @test abs(score(w,cut(W))-formula(g.W,g.F,(W[1]-minimum(W))/2,a,t))<1e-10
    end
    println("replay ",g.seed," vector norm error ",err)
end
@testset "geometry / independent ODE-free replay" begin
    @test length(unique([g.seed for g in dataset]))==length(dataset)==48
    for g in dataset
        for (x,J) in [(g.x,g.F),(g.y,g.G)]
            @test minimum(J[g.W.>0])>maximum(J[g.W.==0])
            @test all(isapprox(J[i,j]*norm(x[:,i]-x[:,j])^6,2π*862690/4;rtol=1e-12)
                for i=1:g.n for j=i+1:g.n)
        end
        @test maximum(abs,g.x-g.y)<=.10000001
    end
    for n in (12,14,16),f in (1,2)
        verify(first(g for g in dataset if g.n==n && g.f==f))
    end
end
