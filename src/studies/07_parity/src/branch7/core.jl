using LinearAlgebra, Statistics, SHA, Random
BLAS.set_num_threads(1)
const out="out_quantum_stage7"
const lib=abspath(out,"evolve.so")
const K6=2π*862690/4
const previous=joinpath(@__DIR__,"../transfer3")
hexfile(path)=bytes2hex(sha256(read(path)))
function reuse(file,hash,start,stop)
    src=read(joinpath(previous,file),String)
    @assert bytes2hex(sha256(src))==hash
    include_string(Main,src[first(findfirst(start,src)):first(findfirst(stop,src))-1])
end
reuse("testgrid.jl","bc04a8009da4aecbae52452832e2e13fb312081a371b5a96419344f5b0c3bfe4",
      "function diagcost(","function scan(")
rows(f)=split.(readlines(joinpath(out,f*".csv"))[2:end],',')
put(io,items...)=println(io,join(items,","))
function seal(id,names)
    open(out*"/"*id*".sha256","w") do io
        for f in names
            println(io,hexfile(out*"/"*f*".csv"),"  ",f,".csv")
        end
    end
end
function verifylock(id)
    for line in readlines(out*"/"*id*".sha256")
        digest,name=split(line)
        @assert hexfile(out*"/"*name)==digest
    end
end
function coupling(x)
    n=size(x,2)
    [i==j ? 0. : K6/norm(x[:,i]-x[:,j])^6 for i=1:n,j=1:n]
end
function graphs(name="graphs",count=24)
    gs=NamedTuple[]
    table=rows(name)
    for id in unique(first.(table))
        z=filter(r->r[1]==id,table)
        seed,n,f=parse.(Int,z[1][1:3])
        W=zeros(n,n);J=zeros(n,n);x=zeros(3,n)
        for r in z
            i,j=parse.(Int,r[4:5])
            W[i,j]=W[j,i]=parse(Float64,r[6])
            J[i,j]=J[j,i]=parse(Float64,r[7])
            x[:,i]=parse.(Float64,r[8:10])
        end
        a=Int.(W.>0)
        @assert length(z)==n*(n+1)÷2 && minimum((I+a)^n)>0 && tr(a^3)>0
        @assert abs(mean(W[W.>0])-.75)<1e-12 && minimum(J[W.>0])>maximum(J[W.==0])
        @assert maximum(abs.(coupling(x)-J))<1e-12
        push!(gs,(;seed,n,f,W,J,x,C=normcut(W),occ=count_ones.(0:2^n-1)))
    end
    @assert length(gs)==count
    gs
end
function durations(g,p,mode,k)
    rng=MersenneTwister(g.seed+7000)
    weights(n)=(z=.8 .+ .4rand(rng,n);z/sum(z))
    b=[.15; .42 .* (p==3 ? [.5,.5] : weights(4))]
    x=k/4
    a=[x;mode=="cap" ? .25 : 2.25-x;.25 .*weights(p-2)]
    t=.1+sum(a)+sum(b)
    @assert abs(t-(mode=="cap" ? 1.17+x : 3.17))<1e-12
    @assert minimum(a)>=.04 && minimum(b)>=.025 && maximum(b)<=.215
    (;a,b,t)
end
