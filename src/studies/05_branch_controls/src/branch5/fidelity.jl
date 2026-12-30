include("spectral.jl")
const Kry=Base.require(Base.PkgId(Base.UUID("0b1a1467-8014-51b9-945f-bf0ae24f4b77"),"KrylovKit"))
function evolve(M,t,u)
    v,info=Kry.exponentiate(Hermitian(M),-im*t,u;ishermitian=true,krylovdim=40,tol=1e-11)
    @assert info.converged==1 && abs(norm(v)-1)<1e-9
    v
end
function testone(g)
    io=IOBuffer()
    A=operators(g);D=Diagonal(A.d)
    m=init(g.J,fill(.5,g.n))
    for p in (3,5),w in selected(g,p)
        w.arm in ("A","B","P") || continue
        v=copy(m.v)
        for l=1:p
            a,b=w.h[2l-1:2l]
            θ=15.7b*sgn(w.code,l)
            reduced=θ-π*ceil(Int,θ/π-.5)
            c=.5+sin(2θ)/(4θ)
            B=c*D+(1-c)*A.yy+sin(θ)^2/(2θ)*A.yz
            G=(reduced/2)*A.xx+b*B+a*D
            u=first(even(v,A.D))
            cost=cis.(-a.*A.d).*u
            product=evolve(A.xx,reduced/2,evolve(B,b,cost))
            generator=evolve(G,1.,u)
            step!(v,m,w.h,w.code,l)
            exact=first(even(v,A.D))
            put(io,g.seed,g.f,p,w.arm,l,abs2(dot(exact,product)),abs2(dot(exact,generator)))
        end
    end
    String(take!(io))
end
jobs=[Threads.@spawn testone(g) for g in graphs() if g.n==10]
open(out*"/fidelity.csv","w") do io
    println(io,"seed,f,p,arm,layer,product,generator")
    foreach(t->print(io,fetch(t)),jobs)
end
