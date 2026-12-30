# Re-use the exact Phase 1 protocol and pulse vectors. No fitting.
using Statistics, Random, Printf
include(abspath("quantum_audit/segment12.jl"))
const dst="out_quantum_reassessment"
mkpath(dst)
const code=read("r3g_sge_integrated.jl",String)
@assert bytes2hex(sha256(code))=="b10ef030c02ff4dbfbdcf0409499c022713a6fc1ba95c17c4f8867de2e3a8ab7"
for name in ("make_reg3_graph","make_reg3_weighted_graph")
    pos=findfirst("function "*name*"(",code)
    include_string(Main,code[first(pos):last(findnext("\nend\n",code,last(pos)))])
end
const records=[split(line,',',keepempty=true) for line in readlines(root*"/pulses.csv")[2:end]]
function polish(cut,start)
    cur=start
    count=0
    while true
        neighbors=[xor(cur-1,1<<j)+1 for j=0:11]
        next=neighbors[argmax(cut[neighbors])]
        cut[next]<=cut[cur]+1e-12 && return (cut[cur],count)
        cur=next
        count+=1
    end
end
function magnetization(g,prep,gamma)
    after=cis.(-gamma.*g.D).*prep
    mean(real(dot(after,Xj,after)) for Xj in X)
end
function run()
    check=open(dst*"/magnetization.csv","w")
    println(check,"i,protocol,gamma,mean_x")
    grid=[split(line,',') for line in readlines(root*"/grids.csv")[2:end]]
    h=open(dst*"/geometry.csv","w")
    t=open(dst*"/replays.csv","w")
    println(h,"i,seed,correlation,target_of_real_opt,target_of_full_opt,real_of_full_opt,tail_crossing,rounded,polished,steps,target_rounded,target_polished,target_steps,unscaled_phase,first_cost_p20,rounded_one,random_search,random_success")
    println(t,"i,label,p,r,archived,realized,target,real_success,target_success,retained,real_after_one,real_after_search")
    for i=1:20
        g=graph12(i)
        idx=findall(startswith("INSTANCE"),dataset)[i]
        seed=parse(Int,match(r"seed=(\d+)",dataset[idx]).captures[1])
        edges,w=make_reg3_weighted_graph(12,seed)
        @assert g.edges==edges
        rho=cor(w,g.weights)
        @assert abs(parse(Float64,match(r" fidelity=([0-9.]+)",dataset[idx+5]).captures[1])-rho)<1e-12
        W=sum(w[l]*(1 .-Z[:,a].*Z[:,b])/2 for (l,(a,b)) in enumerate(edges))
        W./=maximum(W)
        R=g.cut
        # up to an additive constant, -D/2 = C_edges + C_nonedge.
        B=-g.D./2 .- R.*g.cmax
        o=argmax(R)
        full=argmin(g.D)
        @assert count(R.>1-1e-10)==count(W.>1-1e-10)==count(g.D.<minimum(g.D)+1e-10)==2
        alpha=minimum(g.cmax*(R[o]-R[j])/(B[j]-B[o]) for j=1:4096 if B[j]>B[o]+1.e-10;init=Inf)
        @assert (alpha<1)==(R[full]<1-1.e-10)
        rounded=1+sum(1<<(j-1) for j=1:12 if g.best_p_gnn[j]>.5)
        v,n=polish(R,rounded)
        vw,nw=polish(W,rounded)
        delta=mean(abs.(g.D[x+1]-g.D[xor(x,1<<j)+1]) for x=0:4095,j=0:11)
        gamma=only(parse(Float64,row[13]) for row in records if row[1]=="cold" && row[2]==string(i) && row[4]=="20")
        # Report one step, convergence, and the exact uniform-start expectation.
        firstmove=[max(R[j],maximum(R[xor(j-1,1<<k)+1] for k=0:11)) for j=1:4096]
        localmax=[first(polish(R,j)) for j=1:4096]
        println(h,join((i,seed,rho,W[o],W[full],R[full],alpha,R[rounded],v,n,W[rounded],vw,nw,delta,gamma,firstmove[rounded],mean(localmax),mean(localmax.>1-1e-10)),","))
        flush(h)
        prep=model(g,"cold_start",0.,1.).v
        gridpeak=only(parse(Float64,z[6]) for z in grid if z[1:3]==["cold",string(i),"1"])
        for protocol in ("grid","cold","free")
            angle=protocol=="grid" ? gridpeak : only(parse(Float64,z[13]) for z in records
                if z[1]==protocol && z[2]==string(i) && z[4]=="10")
            println(check,join((i,protocol,angle,magnetization(g,prep,angle)),","))
        end
        for label in ("cold","warm","free")
            m=model(g,label=="warm" ? "gnn_warmstart" : "cold_start",.2,-1.)
            M=spdiagm(m.diag)+sum(m.drive[j]*X[j] for j=1:12)
            for row in records
                row[1]==label && parse(Int,row[2])==i || continue
                p=parse(Int,row[4])
                p in (label=="cold" ? (5,10,20) : label=="warm" ? (3,10) : (10,)) || continue
                x=parse.(Float64,row[13:12+2p])
                @assert all(x.>=0) && abs(sum(x)+.1-parse(Float64,row[11]))<1e-9
                state=m.v
                for (gamma,beta) in eachcol(reshape(x,2,:))
                    state=kry(M,beta,cis.(-gamma.*g.D).*state)
                end
                Q=abs2.(state)
                @assert abs(sum(Q)-1)<1e-9 && abs(dot(Q,R)-parse(Float64,row[10]))<5e-7
                println(t,join((i,label,p,row[3],row[10],dot(Q,R),dot(Q,W),sum(Q[R.>1-1e-10]),sum(Q[W.>1-1e-10]),dot(Q,max.(R,R[rounded])),dot(Q,firstmove),dot(Q,localmax)),","))
            end
        end
        flush(t)
    end
    close(h);close(t);close(check)
    @assert length(readlines(dst*"/replays.csv"))==201
    println("20 sets of original targets and 200 fixed pulses verified")
end
run()
