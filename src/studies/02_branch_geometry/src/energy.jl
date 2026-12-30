# Supplementary mechanism check at n=12 only, following original Appendix D.
using SparseArrays, Random
include("physics.jl")
const Kry=Base.require(Base.PkgId(Base.UUID("0b1a1467-8014-51b9-945f-bf0ae24f4b77"),"KrylovKit"))
const X=[sparse(1:4096,((0:4095).⊻(1<<(j-1))).+1,ones(4096)) for j=1:12]
const Z=[spdiagm(Float64[1-2*((s>>(j-1))&1) for s=0:4095]) for j=1:12]
const Y=[-im*Z[j]*X[j] for j=1:12]
const drive=sum(X)
function edge(H,u,which)
    ev,V,info=Kry.eigsolve(H,u,1,which;ishermitian=true,krylovdim=50,tol=2e-9,maxiter=300)
    err=norm(H*V[1]-ev[1]*V[1])
    @assert info.converged>=1 && err<1e-7
    ev[1],V[1],err
end
function track(g)
    d=diagcost(g.F)
    zz=spdiagm(d)
    yy=sum(g.F[i,j]*(Y[i]*Y[j]) for i=1:12 for j=i+1:12)
    yz=sum(g.F[i,j]*(Y[i]*Z[j]+Z[i]*Y[j]) for i=1:12 for j=i+1:12)
    m=model(d)
    rows=String[]
    u=randn(MersenneTwister(g.seed+1000),ComplexF64,2048)
    for rec in readlines(dest*"/runs/$(g.seed)_opt")
        r=split(rec,',')
        r[2]=="full" && r[5]=="5" || continue
        r[3] in ("short","long") || (r[3]=="fixed" && r[4]=="1") || continue
        x=parse.(Float64,r[13:22])
        v=copy(m.v)
        for (k,(a,b)) in enumerate(eachcol(reshape(x,2,:)))
            step!(m,v,v,a,b)
            b==0 && continue
            r[3]!="fixed" && k>1 && continue
            theta=omega*b
            t=theta-π*ceil(Int,theta/π-.5)
            c=.5+sin(2theta)/(4theta)
            G=(t/2)*drive+b*(c*zz+(1-c)*yy+(sin(theta)^2/(2theta))*yz)+a*zz
            A=G[1:2048,1:2048]
            B=G[1:2048,4096:-1:2049]
            even,odd=A+B,A-B
            lo,state,e1=edge(even,u,:SR)
            l2,_,e2=edge(odd,u,:SR)
            hi,_,e3=edge(even,u,:LR)
            h2,_,e4=edge(odd,u,:LR)
            low=min(lo,l2)
            vplus=v[1:2048]+v[4096:-1:2049]
            ratio=(real(dot(v,G*v))-low)/(max(hi,h2)-low)
            F=abs2(dot(state,vplus))/sum(abs2,vplus)
            push!(rows,join((g.seed,r[3],k,a,b,ratio,F,maximum((e1,e2,e3,e4))),","))
        end
        @assert abs(score(v,cut(diagcost(g.W)))-parse(Float64,r[8]))<1e-9
    end
    rows
end
function runenergy()
    gs=filter(g->g.n==12,dataset)
    tasks=[Threads.@spawn track(g) for g in gs]
    open(dest*"/energy.csv","w") do io
        line(io,"seed,policy,layer,gamma,beta,energy,fidelity,residual")
        for t in tasks
            foreach(r->println(io,r),fetch(t))
            flush(io)
        end
    end
end
runenergy()
