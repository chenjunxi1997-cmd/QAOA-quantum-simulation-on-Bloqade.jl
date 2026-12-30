using Random, Statistics, LinearAlgebra, SHA, Optim
BLAS.set_num_threads(1)
const out="out_quantum_stage4"
mkpath(out)
const K6=2π*862690/4
function extract(file,sha,names)
    src=read(file,String)
    @assert bytes2hex(sha256(src))==sha
    for name in names
        start=first(findfirst("function "*name*"(",src))
        include_string(Main,src[start:last(findnext("\nend\n",src,start))])
    end
end
extract(joinpath(@__DIR__,"../branch_geometry/graphs.jl"),
 "3f1f00468594d023ed1b4f6cb109e142d9ed60e866b7ac008dcb21d582cc9d97",["good","layout","physical"])
extract("r3g_sge_integrated.jl","b10ef030c02ff4dbfbdcf0409499c022713a6fc1ba95c17c4f8867de2e3a8ab7",["make_reg3_graph"])
function edges(n,seed,pair)
    if pair
        E=make_reg3_graph(n,seed)
        i,j=first(E)
        k=findfirst(e->!(i in e || j in e),E)
        return E,[1,k]
    end
    rng=MersenneTwister(seed)
    v=rand(rng,1:n)
    E=[minmax(i,mod1(i+1,n)) for i=1:n]
    for j in shuffle(rng,[j for j=1:n if j!=v && minmax(v,j) ∉ E])[1:2]
        push!(E,minmax(v,j))
    end
    E,Int[]
end
function group(n,pair)
    start=(pair ? 2410000 : 2510000)+1000n
    data=NamedTuple[]
    attempts=String[]
    slot=1
    for seed=start:start+499
        E,removed=edges(n,seed,pair)
        w=rand(MersenneTwister(seed+1000),length(E))
        w=isodd(slot) ? .65 .+ .2w : .5 .+ .5w
        s=(.85,1.05,1.25,1.45)[mod1(slot,4)]
        rows=NamedTuple[]
        fail="ok"
        for kind in (pair ? ("parent","child") : ("ring",))
            W=zeros(n,n)
            for (k,(i,j)) in enumerate(E)
                kind=="child" && k in removed && continue
                W[i,j]=W[j,i]=w[k]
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
            push!(rows,(;seed,n,slot,kind,W,J,x,it,s))
        end
        push!(attempts,join((seed,n,slot,fail),","))
        fail=="ok" || continue
        append!(data,rows)
        slot+=1
        slot>(pair ? 8 : 4) && break
    end
    @assert slot==(pair ? 9 : 5)
    data,attempts
end
function pulses()
    src=read("out_quantum_fix_v1/pulses.csv",String)
    @assert bytes2hex(sha256(src))=="b7010d6f9370a3b08df79c8b70d926c3b1e10faf01a00e43697cf09fa81f6063"
    rows=split.(split(chomp(src),'\n')[2:end],',')
    open(out*"/bank.csv","w") do io
        println(io,"p,arm,source,count,g1,b1,g2,b2,g3,b3,g4,b4,g5,b5")
        for p in (1,2,3,5),arm in ("A","B")
            pool=[r for r in rows if parse(Int,r[4])==p && (arm=="A" ? r[1]=="cold" : r[1]=="free" && parse(Float64,r[13])>1)]
            h=[parse.(Float64,r[13:12+2p]) for r in pool]
            k=argmin([sum(norm(x-y,1) for y in h) for x in h])
            println(io,join((p,arm,pool[k][2],length(h),h[k]...,fill("",10-2p)...),","))
        end
    end
end
pulses()
jobs=[Threads.@spawn group(n,pair) for pair in (true,false) for n in (pair ? (12,14,16) : (12,14,16,18))]
parts=fetch.(jobs)
open(out*"/attempts.csv","w") do io
    println(io,"seed,n,slot,status")
    foreach(r->println(io,r),vcat(last.(parts)...))
end
open(out*"/graphs.csv","w") do io
    println(io,"seed,n,slot,kind,scale,i,j,w,J,x,y,z,it")
    for g in vcat(first.(parts)...),i=1:g.n,j=i:g.n
        println(io,join((g.seed,g.n,g.slot,g.kind,g.s,i,j,g.W[i,j],g.J[i,j],g.x[:,i]...,g.it),","))
    end
end
