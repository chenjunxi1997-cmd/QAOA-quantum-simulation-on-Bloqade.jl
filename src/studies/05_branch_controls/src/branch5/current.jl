# Post-hoc physical current check, no effective generator or parity projection.
include("core.jl")
locked()
function flux(g)
    L=length(g.C)
    # From i[H,C], C is already normalized to total input edge weight.
    nb=[1+xor(k,1<<(j-1)) for k=0:L-1,j=1:g.n]
    comm=g.C[nb].-g.C
    function rate(v,x)
        sum(real(im*x*comm[i,j]*conj(v[i])*v[nb[i,j]]) for j=1:g.n for i=1:L)
    end
    nodes=12
    z=eigen(SymTridiagonal(zeros(nodes),[i/sqrt(4i^2-1) for i=1:nodes-1]))
    m=init(g.J,fill(.5,g.n))
    io=IOBuffer()
    for p in (3,5),w in selected(g,p)
        w.arm in ("A","B","P") || continue
        v=copy(m.v)
        for l=1:p
            a,b=w.h[2l-1:2l]
            q0=Q(v,g.C)
            phase!(v,m,a,v)
            @assert abs(Q(v,g.C)-q0)<1e-10
            x=sgn(w.code,l)*7.85
            curr=rate(v,x)
            net=0.;back=0.
            for k=1:nodes
                y=copy(v)
                propagate!(y,m.d,fill(x,g.n),[b*(1+z.values[k])/2],m.buf)
                dq=b*z.vectors[1,k]^2*rate(y,x)
                net+=dq;back+=min(dq,0.)
            end
            propagate!(v,m.d,fill(x,g.n),[b],m.buf)
            q1=Q(v,g.C)
            err=abs(q1-q0-net)
            @assert err<1e-8
            put(io,g.seed,g.f,p,w.arm,l,a,b,q0,q1,curr,net,back,err)
        end
        @assert abs(Q(v,g.C)-w.q)<1e-9
    end
    String(take!(io))
end
jobs=[Threads.@spawn flux(g) for g in graphs() if g.n==10]
open(out*"/current.csv","w") do io
    println(io,"seed,f,p,arm,layer,gamma,beta,Q0,Q1,initial,integral,negative,error")
    foreach(t->print(io,fetch(t)),jobs)
end
