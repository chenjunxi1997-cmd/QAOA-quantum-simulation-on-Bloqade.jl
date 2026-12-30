using Optim
include("gnn.jl")
const out="out_quantum_stage3"
mkpath(out)
const K6=2π*862690/4
const priorcode=joinpath(@__DIR__,"..","branch_geometry")
function source(name,hash)
    x=read(joinpath(priorcode,name*".jl"),String)
    @assert bytes2hex(sha256(x))==hash
    x
end
for n in ("layout","physical","good")
    extract(source("graphs","3f1f00468594d023ed1b4f6cb109e142d9ed60e866b7ac008dcb21d582cc9d97"),"function "*n*"(")
end
extract(source("physics","17ad25e332fca06688c5632234867515d4bfb8f14afb81e4f0b4f5464b88e4e9"),"function formula(")
extract(source("follow","c679b41f2b6f000247f0eda963d882388d8bf598ce3e39e1116f00d9b916eab4"),"function response(")
line(io,args...)=println(io,join(args,","))
function topology(n,f,seed)
    rng=MersenneTwister(seed)
    E=Set{Tuple{Int,Int}}()
    deg=zeros(Int,n)
    function add(i,j)
        (i==j || minmax(i,j) in E) && return
        push!(E,minmax(i,j))
        deg[i]+=1
        deg[j]+=1
    end
    if f==1
        k=rand(rng,5:2:n-3)
        for i=1:k
            add(i,mod1(i+1,k))
        end
        for i=k+1:n
            add(i,rand(rng,[j for j=1:i-1 if deg[j]<4]))
        end
    elseif f==2
        k=n÷3
        for j=0:k-1
            a=3j+1
            add(a,a+1)
            add(a+1,a+2)
            add(a+2,a)
            j>0 && add(a,a-1)
        end
        for i=3k+1:n
            add(i,rand(rng,1:3k))
        end
    else
        for i=1:n
            add(i,mod1(i+1,n))
        end
        for (i,j) in shuffle(rng,[(i,j) for i=1:n for j=i+1:n])
            length(E)==n+n÷3 && break
            max(deg[i],deg[j])<5 && add(i,j)
        end
        maximum(deg)<4 && return nothing
    end
    p=randperm(rng,n)
    sort!([minmax(p[i],p[j]) for (i,j) in E])
end
function group(n,f)
    data=NamedTuple[]
    attempts=String[]
    start=1320000+1000n+100*f
    for seed=start:start+99
        slot=length(data)+1
        s=(.8,1.,1.2)[mod1(slot,3)]
        law=slot<=3 ? "smooth" : "bimodal"
        push!(attempts,join((seed,n,f,law,s,"topology"),","))
        e=topology(n,f,seed)
        isnothing(e) && continue
        rng=MersenneTwister(seed+1000)
        w=slot<=3 ? .5 .+ .5rand(rng,length(e)) :
            [rand(rng,(.42,.96))+.12rand(rng) for _ in e]
        w .*= .75s/mean(w)
        W=zeros(n,n)
        for (val,(i,j)) in zip(w,e)
            W[i,j]=W[j,i]=val
        end
        good(W,f) || continue
        attempts[end]=replace(attempts[end],"topology"=>"separation")
        x,it=layout(W,seed)
        J=physical(W,x)
        J===nothing && continue
        attempts[end]=replace(attempts[end],"separation"=>"accepted")
        gnn,_=gnn_infer_weighted(params,e,[J[i,j] for (i,j) in e],n)
        push!(data,(;n,f,law,seed,s=mean(w)/.75,J,W,x,it,gnn))
        length(data)==6 && break
    end
    data,attempts
end
function sources()
    file="out_quantum_fix_v1/pulses.csv"
    @assert bytes2hex(sha256(read(file)))=="b7010d6f9370a3b08df79c8b70d926c3b1e10faf01a00e43697cf09fa81f6063"
    rows=split.(readlines(file)[2:end],',')
    bank=Dict{String,Vector{Float64}}()
    for (label,tag,p) in [("free","free",5),("cold","bounded",5),("warm","gnn",3)]
        pool=filter(y->y[1]==label && y[3]=="1" && y[4]==string(p),rows)
        @assert length(pool)==20
        vecs=[parse.(Float64,y[13:12+2p]) for y in pool]
        idx=argmin([sum(norm(x-z,1) for z in vecs) for x in vecs])
        bank[tag]=vecs[idx]
        println(tag," medoid source ",pool[idx][2]," ",vecs[idx])
        tag=="bounded" && (bank["transfer"]=median.(collect.(zip(vecs...))))
    end
    bank["linear"]=vcat([[.75*(k/5)*π,.75*(1-k/5)*π/2] for k=1:5]...)
    bank
end
function prepare()
    jobs=[Threads.@spawn group(n,f) for n in (12,16,18) for f=1:3]
    parts=fetch.(jobs)
    graphs=vcat(first.(parts)...)
    bank=sources()
    open(out*"/attempts.csv","w") do io
        line(io,"seed,n,family,law,scale,status")
        foreach(y->println(io,y),vcat(last.(parts)...))
    end
    open(out*"/graphs.csv","w") do io
        line(io,"seed,n,family,law,scale,i,j,w,J,x,y,z,gnn,iterations")
        for g in graphs,i=1:g.n,j=i:g.n
            line(io,g.seed,g.n,g.f,g.law,g.s,i,j,g.W[i,j],g.J[i,j],g.x[:,i]...,g.gnn[i],g.it)
        end
    end
    open(out*"/schedules.csv","w") do io
        line(io,"seed,kind,p,T,g1,b1,g2,b2,g3,b3,g4,b4,g5,b5")
        for g in graphs,tag in sort(collect(keys(bank)))
            x=copy(bank[tag])
            x[1:2:end]./=g.s
            line(io,g.seed,tag,length(x)÷2,.1+sum(x),x...,fill("",10-length(x))...)
        end
    end
    open(out*"/analytic.csv","w") do io
        line(io,"seed,k,l,shift,comm")
        for g in graphs,k=0:26,l=6:9
            a=k/10/g.s+.05
            t=l*π/10
            b=t/15.7
            denom=sum(g.W)/2
            S=formula(g.W,g.J,denom,a+b/2,t)
            K=formula(g.W,g.J,denom,a,t)+b*response(g.W,g.J,denom,a,t)
            line(io,g.seed,k,l,S,K)
        end
    end
    println("accepted ",length(graphs)," by block ",length.(first.(parts)))
end
abspath(PROGRAM_FILE)==(@__FILE__) && prepare()
