include("core.jl")
checkfreeze()
const density=ARGS==["density"]
const target=density ? joinpath(out,"density") : out
for r in readlines(target*"/MATCH.sha256")
    hash,file=split(r)
    @assert hexfile(target*"/"*file)==hash
end
const table=rows(density ? "density/matching" : "matching")
const ids=unique([(parse(Int,r[1]),String(r[4])) for r in table])
@assert length(ids)==48
function setup(g,e)
    J=g.J./(1+e)^6
    h=vec(sum(g.J-J,dims=2))
    d=diagcost(J)
    for j=1:g.n
        @inbounds @simd for k=0:length(d)-1
            d[k+1]+=h[j]*(1-2*((k>>(j-1))&1))
        end
    end
    v=zeros(ComplexF64,length(d))
    buf=similar(v,2length(d))
    v[1]=1.
    propagate!(v,d,fill(2.5π,g.n),[.1],buf)
    for i=0:length(d)-1
        v[i+1]*=im^(count_ones(i)%4)
    end
    # In the original occupation basis use V=4J and nominal compensating detuning.
    for k in (0,1,7,23,(1<<g.n)-1)
        z=[(k>>(j-1))&1 for j=1:g.n]
        @assert abs(d[k+1]-d[1]-(2dot(z,J*z)-2dot(z,vec(sum(g.J,dims=2)))))<1e-10
    end
    (;d,v,buf,mix=d,x=fill(7.85,g.n))
end
function score(g,c,m,code)
    v=copy(m.v)
    for l=1:c.p
        a,b=c.h[2l-1:2l]
        phase!(v,m,a,v)
        x=isodd(code>>(l-1)) ? -m.x : m.x
        propagate!(v,m.d,x,[b],m.buf)
    end
    checked(v,g.C)
end
function study(g)
    io=IOBuffer()
    few=count(isodd,g.deg)*2<g.n
    @assert few==(g.key[2]=="few")
    for e in (0.,-.005,.005)
        m=setup(g,e)
        for c in candidates(g)
            c.alpha==1 || continue
            rule=few ? sum(isodd(sum(c.m[1:l]))<<(l-1) for l=1:c.p) : 0
            codes=c.arm=="A" ? [0] : e==0 ? collect(0:(1<<c.p)-1) : unique([0,rule])
            for code in codes
                q=score(g,c,m,code)
                code==0 && @assert abs(q-Q(forward(m,c.h),g.C))<1e-10
                println(io,join((g.key...,g.n,e,c.p,c.arm,.1+sum(c.h),rule,code,q),","))
            end
        end
    end
    String(take!(io))
end
function runall()
    jobs=[Threads.@spawn study(sample(key,table;density=density)) for key in ids]
    open(target*"/phases.csv","w") do io
        println(io,"seed,kind,n,e,p,arm,T,rule,code,Q")
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            i%8==0 && (println("pairs ",i÷2);flush(stdout))
        end
    end
end
@time runall()
