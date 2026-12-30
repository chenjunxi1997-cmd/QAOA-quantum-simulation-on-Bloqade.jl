using Optim
include("core.jl")
mkpath(out)
reuse("../branch_geometry/graphs.jl","3f1f00468594d023ed1b4f6cb109e142d9ed60e866b7ac008dcb21d582cc9d97",
      "function good(","function generate(")
function make_edges(n,f,seed)
    rng=MersenneTwister(seed)
    if f==1
        for _=1:200
            a=shuffle(rng,repeat(1:n,3))
            edges=[minmax(a[j],a[j+1]) for j=1:2:3n]
            length(unique(edges))==3n÷2 && all(e->e[1]!=e[2],edges) && return edges
        end
        error("no cubic graph")
    end
    ring=[minmax(i,mod1(i+1,n)) for i=1:n]
    while true
        a=randperm(rng,n)
        chords=[minmax(a[i],a[i+1]) for i=1:round(Int,n/3)]
        isempty(intersect(chords,ring)) && return [ring;chords]
    end
end
function group(n,f)
    start=3510000+1000n+100f
    slot=1
    io=IOBuffer();attempt=IOBuffer()
    for seed=start:start+499
        s=(.9,1.,1.1,1.2)[slot]
        edges=make_edges(n,f,seed)
        w=.5 .+ .5rand(MersenneTwister(seed+1000),length(edges))
        w .*= .75s/mean(w)
        W=zeros(n,n)
        for ((i,j),val) in zip(edges,w)
            W[i,j]=W[j,i]=val
        end
        if !good(W,1)
            put(attempt,seed,n,f,slot,"topology")
            continue
        end
        x,it=layout(W,seed)
        J=physical(W,x)
        if isnothing(J)
            put(attempt,seed,n,f,slot,"separation")
            continue
        end
        put(attempt,seed,n,f,slot,"ok")
        for i=1:n,j=i:n
            put(io,seed,n,f,s,i,j,W[i,j],J[i,j],x[:,i]...,it)
        end
        slot+=1
        slot==5 && break
    end
    @assert slot==5
    String(take!(io)),String(take!(attempt))
end
jobs=[Threads.@spawn group(n,f) for n in (10,12,14) for f in (1,2)]
pieces=fetch.(jobs)
for (k,file,head) in [(1,"graphs","seed,n,f,s,i,j,w,J,x,y,z,it"),(2,"attempts","seed,n,f,slot,status")]
    open(out*"/"*file*".csv","w") do io
        println(io,head)
        foreach(t->print(io,t[k]),pieces)
    end
end
@assert hexfile(out*"/bank.csv")==bankhash
println("graphs ",length(graphs()))
