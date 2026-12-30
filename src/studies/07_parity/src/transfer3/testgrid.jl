using LinearAlgebra, Statistics, SHA
BLAS.set_num_threads(1)
const out="out_quantum_stage3"
const lib=abspath(out,"evolve.so")
for r in readlines(out*"/PREDICTIONS.sha256")
    hash,path=split(r)
    @assert bytes2hex(sha256(read(joinpath(out,path))))==hash
end
lines(name)=split.(readlines(out*"/"*name*".csv")[2:end],',')
const instances=lines("graphs")
const schedules=lines("schedules")
const seeds=unique(first.(instances))
const kinds=("free","bounded","gnn","transfer","linear")
function graph(seed)
    rows=filter(r->r[1]==seed,instances)
    n=parse(Int,rows[1][2])
    s=parse(Float64,rows[1][5])
    W=zeros(n,n)
    J=similar(W)
    p=zeros(n)
    for r in rows
        i,j=parse.(Int,r[6:7])
        W[i,j]=W[j,i]=parse(Float64,r[8])
        J[i,j]=J[j,i]=parse(Float64,r[9])
        p[i]=parse(Float64,r[13])
    end
    controls=Dict(r[2]=>parse.(Float64,r[5:4+2parse(Int,r[3])]) for r in schedules if r[1]==seed)
    @assert all(isfinite,J) && length(rows)==n*(n+1)÷2 && abs(mean(W[W.>0])/.75-s)<1e-10
    (;n,s,seed,W,J,p=clamp.(p,.2,.8),controls)
end
function diagcost(J)
    n=size(J,1)
    D=zeros(2^n)
    for i=1:n,j=i+1:n
        iszero(J[i,j]) && continue
        @inbounds @simd for k=0:length(D)-1
            D[k+1]+=J[i,j]*(1-2*(((k>>(i-1))⊻(k>>(j-1)))&1))
        end
    end
    D
end
function propagate!(V,d,x,t,buf)
    n=length(x)
    @assert length(t) in (1,4) && length(V)==length(t)*(1<<n)
    @assert length(d)==1<<n && length(buf)==2length(d)
    R=maximum(abs,d)+sum(abs,x)
    it=ccall((:gate,lib),Cint,(Cint,Cint,Ptr{ComplexF64},Ptr{Float64},Ptr{Float64},Cdouble,Ptr{Float64},Ptr{ComplexF64}),
        n,length(t),V,d,x,R,t,buf)
    it>0 || error("series error: R=$R, t=$t")
end
function init(J,p)
    n=length(p)
    d=diagcost(J)
    buf=zeros(ComplexF64,2length(d))
    v=zeros(ComplexF64,length(d))
    v[1]=1.
    propagate!(v,d,10 .*asin.(sqrt.(p)),[.1],buf)
    for k=0:length(v)-1
        v[k+1]*=im^(count_ones(k)%4)
    end
    mix=copy(d)
    for j=1:n
        p[j]==.5 && continue
        z=-7.85*(2p[j]-1)
        @inbounds @simd for k=0:length(d)-1
            mix[k+1]+=z*(1-2*((k>>(j-1))&1))
        end
    end
    (;n,d,buf,v,mix,x=15.7 .*sqrt.(p.*(1 .-p)))
end
function phase!(y,m,a,v)
    @inbounds for k in eachindex(v)
        y[k]=cis(-a*m.d[k])*v[k]
    end
end
function forward(m,h)
    y=copy(m.v)
    for l=1:2:length(h)
        phase!(y,m,h[l],y)
        h[l+1]>0 && propagate!(y,m.mix,m.x,[h[l+1]],m.buf)
    end
    @assert abs(sum(abs2,y)-1)<1e-9
    y
end
normcut(W)=let c=diagcost(W); (c[1].-c)./(2c[1]); end
Q(y,C)=sum(abs2(y[i])*C[i] for i in eachindex(C))
function scan(g,io)
    C=normcut(g.W)
    m=init(g.J,fill(.5,g.n))
    times=[l*π/10/15.7 for l=6:9]
    V=zeros(ComplexF64,length(C),4)
    for k=0:26
        phase!(V,m,k/10/g.s,m.v)
        propagate!(V,m.mix,m.x,times,m.buf)
        for (j,v) in enumerate(eachcol(V))
            @assert abs(sum(abs2,v)-1)<1e-9
            println(io,join((g.seed,k,j+5,Q(v,C)),","))
        end
    end
end
function localvals(g)
    ret=zeros(5,2)
    maxsize=0
    for i=1:g.n,j=i+1:g.n
        w=g.W[i,j]
        w==0 && continue
        idx=[i,j,[k for k=1:g.n if k!=i && k!=j && g.W[i,k]+g.W[j,k]>0]...]
        maxsize=max(maxsize,length(idx))
        for (a,A) in enumerate((g.W,g.J))
            J=A[idx,idx]
            cold=init(J,fill(.5,length(idx)))
            warm=init(J,g.p[idx])
            for (l,tag) in enumerate(kinds)
                y=forward(tag=="gnn" ? warm : cold,g.controls[tag])
                edge=sum(abs2(y[k+2])+abs2(y[k+3]) for k=0:4:length(y)-1)
                ret[l,a]+=w*edge
            end
        end
    end
    ret./(sum(g.W)/2),maxsize
end
function testone(seed)
    g=graph(seed)
    C=normcut(g.W)
    pred,width=localvals(g)
    vals=zeros(5,4)
    for (a,t) in enumerate((0.,.25,.5,1.))
        J=g.W+t*(g.J-g.W)
        cold=init(J,fill(.5,g.n))
        warm=init(J,g.p)
        for (l,tag) in enumerate(kinds)
            vals[l,a]=Q(forward(tag=="gnn" ? warm : cold,g.controls[tag]),C)
        end
    end
    geo=[join((seed,kinds[j],width,pred[j,:]...,vals[j,:]...),",") for j=1:5]
    io=IOBuffer()
    scan(g,io)
    println("completed ",seed)
    flush(stdout)
    String(take!(io)),geo
end
function main()
    order=sort(seeds,by=k->parse(Int,k)÷1000,rev=true)
    jobs=[Threads.@spawn testone(seed) for seed in order]
    data=Dict(seed=>fetch(t) for (seed,t) in zip(order,jobs))
    open(out*"/grid.csv","w") do io
        println(io,"seed,k,l,score")
        for seed in seeds
            write(io,data[seed][1])
        end
    end
    open(out*"/geometry.csv","w") do io
        println(io,"seed,kind,maxsize,local0,local1,q0,q25,q50,q1")
        for seed in seeds
            foreach(r->println(io,r),data[seed][2])
        end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && main()
