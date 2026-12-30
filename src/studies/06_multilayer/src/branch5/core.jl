using LinearAlgebra, Statistics, SHA
BLAS.set_num_threads(1)
const out="out_quantum_stage5"
const lib=abspath(out,"evolve.so")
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
using Random
const K6=2π*862690/4
const bankhash="e97a1e555f35586a917a16bc1b7f9d03e585bfe1002de3d56878b6113968c71f"
put(io,items...)=println(io,join(items,","))
function graphs()
    gs=NamedTuple[]
    table=rows("graphs")
    for id in unique(first.(table))
        z=filter(r->r[1]==id,table)
        seed,n,f=parse.(Int,z[1][1:3])
        s=parse(Float64,z[1][4])
        W=zeros(n,n);J=zeros(n,n);x=zeros(3,n)
        for r in z
            i,j=parse.(Int,r[5:6])
            W[i,j]=W[j,i]=parse(Float64,r[7])
            J[i,j]=J[j,i]=parse(Float64,r[8])
            x[:,i]=parse.(Float64,r[9:11])
        end
        a=Int.(W.>0)
        @assert length(z)==n*(n+1)÷2 && minimum((I+a)^n)>0 && any(tr(a^k)>0 for k=3:2:n)
        @assert abs(mean(W[W.>0])-.75s)<1e-12 && minimum(J[W.>0])>maximum(J[W.==0])
        @assert all(isapprox(J[i,j]*norm(x[:,i]-x[:,j])^6,K6;rtol=1e-12) for i=1:n for j=i+1:n)
        odd=count(isodd,vec(sum(a,dims=1)))
        @assert odd==(f==1 ? n : 2)
        push!(gs,(;seed,n,f,s,W,J,x,odd,C=normcut(W)))
    end
    @assert length(gs)==24
    gs
end
total(g,p)=.1+.15*get(g,:clock,p)+2/g.s
function ranges(g,p,long)
    lo=repeat([.04,.025],p)
    hi=repeat([1/g.s,.215],p)
    if long
        lo[1]=1.35/g.s
        hi[1]=1.95/g.s
    end
    lo,hi
end
sgn(code,l)=isodd(code>>(l-1)) ? -1. : 1.
function step!(v,m,h,code,l)
    phase!(v,m,h[2l-1],v)
    propagate!(v,m.d,sgn(code,l).*m.x,[h[2l]],m.buf)
    v
end
function score(g,m,h,code)
    v=copy(m.v)
    for l=1:length(h)÷2
        step!(v,m,h,code,l)
    end
    @assert abs(norm(v)-1)<1e-9
    Q(v,g.C)
end
function locked()
    for r in readlines(out*"/LOCK.sha256")
        digest,name=split(r)
        @assert hexfile(out*"/"*name)==digest
    end
end
function selected(g,p)
    records=filter(r->parse(Int,r[1])==g.seed && parse(Int,r[4])==p,rows("selected"))
    @assert length(records)==5
    [(;arm=String(r[5]),q=parse(Float64,r[7]),code=parse(Int,r[8]),h=parse.(Float64,r[9:8+2p])) for r in records]
end
