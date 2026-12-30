using Random, Statistics, LinearAlgebra, SHA, Optim
BLAS.set_num_threads(1)
const density=ARGS==["density"]
const dir=density ? "out_quantum_stage4/density" : "out_quantum_stage4"
mkpath(dir)
const K6=2π*862690/4
src=read(joinpath(@__DIR__,"../branch_geometry/graphs.jl"),String)
@assert bytes2hex(sha256(src))=="3f1f00468594d023ed1b4f6cb109e142d9ed60e866b7ac008dcb21d582cc9d97"
for name in ("layout","good","physical")
    k=first(findfirst("function "*name*"(",src))
    include_string(Main,src[k:last(findnext("\nend\n",src,k))])
end
function matching(n,seed)
    rng=MersenneTwister(seed)
    ring=[minmax(i,mod1(i+1,n)) for i=1:n]
    while true
        a=randperm(rng,n)
        M=[minmax(a[j],a[j+1]) for j=1:2:n]
        isempty(intersect(M,ring)) && return [ring;M]
    end
end
function samecount(n,seed)
    rng=MersenneTwister(seed)
    ring=[minmax(i,mod1(i+1,n)) for i=1:n]
    k=round(Int,n/3)
    function chords(step)
        while true
            a=randperm(rng,n)
            c=[minmax(a[j],a[j+1]) for j=1:step:k*step]
            isempty(intersect(c,ring)) && return [ring;c]
        end
    end
    many=chords(2)
    few=chords(1)
    few,many
end
function generate(n)
    start=(density ? 2810000 : 2710000)+1000n
    logs=String[]
    kept=NamedTuple[]
    for seed=start:start+999
        slot=length(kept)÷2+1
        e,other=density ? samecount(n,seed) : (matching(n,seed),nothing)
        s=(.85,1.05,1.25,1.45)[mod1(slot,4)]
        w=rand(MersenneTwister(seed+1000),length(e))
        w=isodd(slot) ? .65 .+ .2w : .5 .+ .5w
        rows=NamedTuple[]
        fail="ok"
        for (kind,k) in (("few",round(Int,n/(density ? 3 : 6))),("many",round(Int,n/3)))
            W=zeros(n,n)
            for l=1:n+k
                i,j=(density && kind=="many" ? other : e)[l]
                W[i,j]=W[j,i]=w[l]
            end
            W .*= .75s/mean(W[W.>0])
            if !good(W,1)
                fail=kind*"_topology"
                break
            end
            x,it=layout(W,seed)
            J=physical(W,x)
            if isnothing(J)
                fail=kind*"_separation"
                break
            end
            push!(rows,(;seed,n,slot,kind,s,W,J,x,it))
        end
        push!(logs,join((seed,n,slot,fail),","))
        fail=="ok" || continue
        if density
            a,b=rows
            @assert sort(vec(a.W))≈sort(vec(b.W))
            @assert sum(a.W.>0)==sum(b.W.>0)
        end
        append!(kept,rows)
        length(kept)==16 && break
    end
    @assert length(kept)==16
    kept,logs
end
parts=fetch.([Threads.@spawn generate(n) for n in (12,14,16)])
open(dir*"/matching.csv","w") do io
    println(io,"seed,n,slot,kind,scale,i,j,w,J,x,y,z,it")
    for g in vcat(first.(parts)...),i=1:g.n,j=i:g.n
        println(io,join((g.seed,g.n,g.slot,g.kind,g.s,i,j,g.W[i,j],g.J[i,j],g.x[:,i]...,g.it),","))
    end
end
open(dir*"/match_attempts.csv","w") do io
    println(io,"seed,n,slot,status")
    foreach(x->println(io,x),vcat(last.(parts)...))
end
open(dir*"/MATCH.sha256","w") do io
    for name in ("matching.csv","match_attempts.csv")
        println(io,bytes2hex(sha256(read(joinpath(dir,name)))),"  ",name)
    end
end
