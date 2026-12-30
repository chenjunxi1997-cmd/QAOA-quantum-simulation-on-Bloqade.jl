include("physics.jl")
const policies=(:free,:first,:fixed,:adaptive,:short,:long)
function inter(x)
    q=length(x)÷2
    [((i-1)*(i==1 ? 0. : x[2i-4+j])+(q-i+1)*(i>q ? 0. : x[2i-2+j]))/q
        for i=1:q+1 for j=1:2]
end
function cap!(x,cap)
    for i=1:2:length(x)
        x[i]=min(x[i],cap((i+1)÷2))
    end
    sum(x)>5.1 && (x .*=5.1/sum(x))
    x
end
function search(g,m,c,ce,policy,ip,io,label)
    top=2.6/g.s
    a0=policy==:adaptive ? root(g.F,top)[1] : 0.
    cap(k)=policy==:scale ? 1/g.s : policy==:adaptive ? a0 :
        policy==:fixed || (policy==:first && k==1) ? 1. :
        policy==:short && k==1 ? 1/g.s : top
    low=policy==:long ? 1/g.s : 0.
    y=similar(m.v)
    best=copy(m.v)
    prev=similar(y)
    x=Float64[]
    evals=0
    for p=1:5
        copyto!(prev,best)
        choices=Vector{Float64}[]
        if p==1
            for j=1:8,k in (0.65,0.75,0.85)
                push!(choices,[low+(cap(1)-low)*(j-.5)/8,k*π/omega])
            end
        else
            # One slot per search rule: identity, 14 common appends, 1
            # additional append or INTERP. Reserve time for subsequent layers.
            push!(choices,[x;0.;0.])
            for j=1:15
                if j==15 && ip
                    push!(choices,cap!(inter(x),cap))
                    break
                end
                remain=max(0.,5.1-sum(x)-.10*(5-p))
                beta=min(π*(.60+.39*mod(j*7,16)/16)/omega,remain/2)
                maxg=min(cap(p),max(0.,remain-beta))
                push!(choices,[x;maxg*mod(j*5,16)/16;beta])
            end
        end
        bestv=-Inf
        win=0
        for (j,h) in enumerate(choices)
            @assert all(h.>=0) && sum(h)<=5.1+1e-10
            if p>1 && j==16 && ip
                path!(m,y,h)
            else
                step!(m,y,prev,h[end-1],h[end])
            end
            val=score(y,c)
            evals+=1
            if val>bestv
                bestv=val
                x=h
                win=j
                copyto!(best,y)
            end
        end
        @assert all(x[2k-1]<=cap(k)+1e-10 for k=1:p)
        step!(m,y,m.v,x[1],0.)
        line(io,g.seed,label,policy,Int(ip),p,evals,win,bestv,score(best,ce),
            sum(x)+.1,mx(y,g.n),mx(best,g.n),x...,fill("",10-2p)...)
    end
    @assert evals==88
    x
end
function staticcheck(d0,de,df)
    e=cut(de)
    w=cut(d0)
    k=argmin(de)
    j=argmin(df)
    idx=argmin(d0)
    b=(de.-df)./2
    a=minimum(((de[q]-de[k])/2/(b[q]-b[k]) for q in eachindex(b)
        if b[q]>b[k]+1e-10);init=Inf)
    @assert (a<1)==(e[j]<1-1e-10)
    (w[k],e[j],w[j],a,e[idx])
end
function observe(d,c,x)
    m=model(d)
    score(path!(m,similar(m.v),x),c)
end
function execute(g,folder)
    d0=diagcost(g.W)
    C=cut(d0)
    de=diagcost(g.F.*(g.W.>0))
    ce=cut(de)
    df=diagcost(g.F)
    m=model(df)
    y=similar(m.v)
    path=folder*"/"*string(g.seed)
    open(path*"_grid","w") do io
        for k=0:26
            a=k/10/g.s
            step!(m,y,m.v,a,0.)
            mag=mx(y,g.n)
            for l=6:9
                step!(m,y,m.v,a,l*π/10/omega)
                line(io,g.seed,k,l,score(y,C),score(y,ce),mag)
            end
        end
    end
    open(path*"_opt","w") do io
        for pol in policies, ip in (false,true)
            pol in (:short,:long) && ip && continue
            search(g,m,C,ce,pol,ip,io,"full")
        end
        for (name,d) in [("ideal",d0),("edges",de)]
            search(g,model(d),C,ce,:fixed,true,io,name)
        end
    end
    x=schedule(g.s)
    r0=observe(d0,C,x)
    open(path*"_geometry","w") do io
        for (j,J) in enumerate((g.F,g.G))
            E=J.*(g.W.>0)
            de2=diagcost(E)
            df2=diagcost(J)
            delta=df2-d0
            rq=observe(d0+.25delta,C,x)
            rh=observe(d0+.5delta,C,x)
            prediction=3r0-8rq+6rh
            edges=observe(de2,C,x)
            tail=observe(d0+(df2-de2),C,x)
            full=observe(df2,C,x)
            line(io,g.seed,j,sum(J-E)/sum(E),norm(E-g.W)/norm(g.W),
                staticcheck(d0,de2,df2)...,r0,rq,rh,prediction,edges,tail,full,sum(x)+.1)
        end
    end
    println("finished ",g.seed)
    flush(stdout)
end
const headers=[
    ("grid","seed,k,l,score,realized,mx"),
    ("opt","seed,model,policy,interp,p,calls,win,score,realized,T,mx1,mxf,"*join(["g$i,b$i" for i=1:5],",")),
    ("geometry","seed,layout,eta,rel_error,W_of_E,E_of_F,W_of_F,alpha,E_of_W,r0,r25,r50,quad,edge,tail,full,T")]
function run()
    folder=dest*"/runs"
    mkpath(folder)
    open(dest*"/predictions.csv","w") do io
        line(io,"seed,k,l,gamma,beta,raw,adj,chi,root,found")
        for g in dataset
            predict(g,io)
        end
    end
    open(dest*"/reference.csv","w") do io
        line(io,"scale,g1,b1,g2,b2,g3,b3,g4,b4,g5,b5")
        for s in (.75,1.,1.25)
            line(io,s,schedule(s)...)
        end
    end
    Threads.@threads :dynamic for i in eachindex(dataset)
        execute(dataset[end+1-i],folder)
    end
    for (name,header) in headers
        open(dest*"/"*name*".csv","w") do io
            line(io,header)
            for g in dataset
                write(io,read(folder*"/"*string(g.seed)*"_"*name))
            end
        end
    end
end

abspath(PROGRAM_FILE)==(@__FILE__) && run()
