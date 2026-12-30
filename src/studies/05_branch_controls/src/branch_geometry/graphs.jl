using Optim, Random, SHA, Statistics, LinearAlgebra, Serialization
BLAS.set_num_threads(1)
const locked=ARGS==["lock"]
const follow=ARGS==["follow"]
const dest=locked ? "out_quantum_stage2/lock" : follow ? "out_quantum_stage2/follow" : "out_quantum_stage2"
mkpath(dest)
const code=read("r3g_sge_integrated.jl",String)
@assert bytes2hex(sha256(code))=="b10ef030c02ff4dbfbdcf0409499c022713a6fc1ba95c17c4f8867de2e3a8ab7"
for name in ("make_reg3_graph","make_reg3_weighted_graph")
    pos=findfirst("function "*name*"(",code)
    include_string(Main,code[first(pos):last(findnext("\nend\n",code,last(pos)))])
end
const K6=2π*862690/4
function good(W,f)
    n=size(W,1)
    A=W.>0
    f==2 && tr(A*A*A)==0 && return false
    color=zeros(Int,n)
    color[1]=1
    odd=false
    for _=1:n, i=1:n,j=1:n
        color[i]==0 && continue
        if A[i,j]
            odd |= color[i]==color[j]
            color[j]==0 && (color[j]=-color[i])
        end
    end
    odd && all(!iszero,color)
end
# Same attraction and repulsion as the target3d potential, with explicit gradient.
function layout(W,seed)
    n=size(W,1)
    r=mean((K6 ./ W[W.>0]).^(1/6))
    k=3K6.*(W./K6).^(4/3)
    x0=(rand(MersenneTwister(seed+6000),3,n).-0.5).*r.*(n/0.7405)^(1/3)
    function energy(x,G=nothing)
        G===nothing || fill!(G,0.)
        v=0.
        for j=2:n,i=1:j-1
            q=sum((x[a,i]-x[a,j])^2 for a=1:3)+1e-6
            v+=K6/q^3+k[i,j]*q
            if G!==nothing
                h=2*(k[i,j]-3K6/q^4)
                for a=1:3
                    b=h*(x[a,i]-x[a,j])
                    G[a,i]+=b
                    G[a,j]-=b
                end
            end
        end
        v
    end
    res=optimize(energy,(G,x)->energy(x,G),x0,LBFGS(),Optim.Options(iterations=20*n^2))
    Optim.minimizer(res),Optim.iterations(res)
end
function physical(W,x)
    n=size(W,1)
    J=[i==j ? 0. : K6/norm(x[:,i]-x[:,j])^6 for i=1:n,j=1:n]
    minimum(J[W.>0])>maximum(J[W.==0]) ? J : nothing
end
function generate(n,f,quota)
    data=NamedTuple[]
    attempts=String[]
    start=(locked ? 920000 : follow ? 820000 : 720000)+1000n+100*f
    for seed=start:start+99
        s=(locked ? (.85,1.10,1.35) : (.75,1.,1.25))[mod1(length(data)+1,3)]
        edges,w=make_reg3_weighted_graph(n,seed)
        W=zeros(n,n)
        for (k,(i,j)) in enumerate(edges)
            f==2 && k==1 && continue
            W[i,j]=W[j,i]=s*w[k]
        end
        push!(attempts,join((n,f,seed,s),",")*",topology")
        good(W,f) || continue
        x,it=layout(W,seed)
        attempts[end]=replace(attempts[end],"topology"=>"separation")
        F=physical(W,x)
        F===nothing && continue
        attempts[end]=replace(attempts[end],"separation"=>"perturbation")
        rng=MersenneTwister(seed+30000)
        for trial=1:100
            y=x .+ 0.2 .*(rand(rng,3,n).-0.5)
            G=physical(W,y)
            G===nothing && continue
            push!(data,(;n,f,seed,s,W,F,G,x,y,it,trial))
            attempts[end]=replace(attempts[end],"perturbation"=>"accepted")
            break
        end
        length(data)==quota && break
    end
    println((n,f,length(data),length(attempts)))
    data,attempts
end
function build()
    quotas=locked ? [(12,6),(14,6),(16,6)] : follow ? [(12,6),(14,5),(16,4)] : [(12,12),(14,8),(16,4)]
    parts=[Threads.@spawn generate(n,f,q) for (n,q) in quotas for f=1:2]
    allparts=fetch.(parts)
    graphs=vcat(first.(allparts)...)
    serialize(dest*"/graphs.jls",graphs)
    open(dest*"/attempts.csv","w") do io
        println(io,"n,family,seed,scale,status")
        foreach(x->println(io,x),vcat(last.(allparts)...))
    end
    open(dest*"/graphs.csv","w") do io
        println(io,"seed,n,family,scale,i,j,w0,J1,J2,x,y,z,x2,y2,z2,iterations,trial")
        for g in graphs,i=1:g.n,j=i:g.n
            println(io,join((g.seed,g.n,g.f,g.s,i,j,g.W[i,j],g.F[i,j],g.G[i,j],g.x[:,i]...,g.y[:,i]...,g.it,g.trial),","))
        end
    end
end
build()
