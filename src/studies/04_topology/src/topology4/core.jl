using LinearAlgebra, Statistics, SHA
BLAS.set_num_threads(1)
const out="out_quantum_stage4"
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
const data=rows("graphs")
const keys4=unique([(parse(Int,r[1]),String(r[4])) for r in data])
const bank=rows("bank")
const depths=(1,2,3,5)
function sample(key,table=data;density=false)
    rs=filter(r->parse(Int,r[1])==key[1] && r[4]==key[2],table)
    n=parse(Int,rs[1][2])
    s=parse(Float64,rs[1][5])
    W=zeros(n,n)
    J=zeros(n,n)
    X=zeros(3,n)
    for r in rs
        i,j=parse.(Int,r[6:7])
        W[i,j]=W[j,i]=parse(Float64,r[8])
        J[i,j]=J[j,i]=parse(Float64,r[9])
        X[:,i]=parse.(Float64,r[10:12])
    end
    E=W.>0
    @assert length(rs)==n*(n+1)÷2 && abs(mean(W[E])-.75s)<1e-12
    @assert all(isapprox(J[i,j]*norm(X[:,i]-X[:,j])^6,2π*862690/4;rtol=1e-12)
                for i=1:n for j=i+1:n)
    @assert minimum(J[E])>maximum(J[.!E])
    @assert minimum((I+Int.(E))^n)>0 && any(tr(Int.(E)^k)>0 for k=3:2:n)
    deg=vec(sum(E,dims=1))
    if key[2] in ("few","many")
        k=round(Int,n/(key[2]=="few" ? 6 : 3))
        if density && key[2]=="few"
            path=round(Int,n/3)
            @assert sort(deg)==[fill(2,n-path-1);3;3;fill(4,path-1)]
        else
            @assert sort(deg)==[fill(2,n-2k);fill(3,2k)]
        end
    else
        @assert sort(deg)==(key[2]=="parent" ? fill(3,n) : key[2]=="child" ?
        [fill(2,4);fill(3,n-4)] : [fill(2,n-3);3;3;4])
    end
    (;key,n,s,W,J,E,deg,tau=π/(1.5s),U=.75s.*E,C=normcut(W))
end
function candidates(g)
    [(;p,arm,alpha,h,m=round.(Int,h[1:2:end]./g.tau)) for r in bank
      for p in (parse(Int,r[1]),) for arm in (r[2],) for alpha in (.9,1.,1.1)
      for h in (parse.(Float64,r[5:4+2p]).*repeat([alpha/g.s,1.],p),)]
end
function signs(g,c,l,mode=:trueframe)
    k=mode==:single ? c.m[l] : sum(c.m[1:l])
    mode==:odd ? fill((-1.)^k,g.n) : (-1.).^(k.*g.deg)
end
function checked(y,C)
    @assert abs(sum(abs2,y)-1)<1e-9
    Q(y,C)
end
function batch(f,name,head)
    @assert length(keys4)==64
    jobs=[Threads.@spawn f(sample(key)) for key in keys4]
    open(joinpath(out,name*".csv"),"w") do io
        println(io,head)
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            i%8==0 && (println(name," ",i);flush(stdout))
        end
    end
end
function checkfreeze()
    for r in readlines(out*"/LOCK.sha256")
        digest,file=split(r)
        @assert hexfile(out*"/"*file)==digest
    end
end
