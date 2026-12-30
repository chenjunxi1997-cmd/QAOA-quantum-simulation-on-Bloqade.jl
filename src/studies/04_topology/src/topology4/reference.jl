include("core.jl")
checkfreeze()
@assert hexfile(joinpath(previous,"evolve.cpp"))=="f3c4d22bae2fa1de4bf6ccad9fc408a93d6147eb644328e3aacfe940b45025dc"
function folded(g,c,m,u,mode=:trueframe,drop=nothing)
    v=copy(m.v)
    for l=1:c.p
        a,b=c.h[2l-1:2l]
        t=c.m[l]*g.tau
        v .*= cis.((t-a).*m.d .- t.*(m.d.-u))
        isnothing(drop) || (v .*= cis.(t.*drop))
        propagate!(v,m.d,m.x.*signs(g,c,l,mode),[b],m.buf)
    end
    v
end
function recover!(g,c,v)
    k=sum(c.m)
    parity=sum(1<<(j-1) for j=1:g.n if isodd(g.deg[j]);init=0)
    factor=(-im)^mod(k*(sum(g.deg)÷2),4)
    for i=0:length(v)-1
        v[i+1]*=factor*(isodd(k*count_ones(i&parity)) ? -1 : 1)
    end
    v
end
function reference(g)
    io=IOBuffer()
    build(J)=init(J,fill(.5,g.n))
    m=build(g.J)
    small=build(g.J./.995^6)
    large=build(g.J./1.005^6)
    weights=build(g.W)
    edges=build(g.J.*g.E)
    uniform=build(g.U)
    drops=(weights.d-uniform.d,edges.d-weights.d,m.d-edges.d)
    for c in candidates(g)
        v=forward(m,c.h)
        q=checked(v,g.C)
        f=folded(g,c,m,uniform.d)
        gap=abs(q-checked(f,g.C))
        err=norm(v-recover!(g,c,f))
        @assert gap<1e-10 && err<1e-9
        actual(x)=checked(forward(x,c.h),g.C)
        counter(mode,drop=nothing)=checked(folded(g,c,m,uniform.d,mode,drop),g.C)
        extras=if c.alpha==1
            base=[actual(x) for x in (uniform,weights,edges)]
            if all(iszero,c.m)
                [base;fill(q,5)]
            else
                [base;counter(:odd);counter(:single);[counter(:trueframe,x) for x in drops]]
            end
        else
            fill("",8)
        end
        println(io,join((g.key...,g.n,c.p,c.arm,c.alpha,q,actual(small),actual(large),gap,err,extras...),","))
    end
    String(take!(io))
end
@time batch(reference,"reference","seed,kind,n,p,arm,alpha,Q,shrink,expand,gap,stateerr,uniform,weights,edges,odd,single,dropW,dropE,dropN")
