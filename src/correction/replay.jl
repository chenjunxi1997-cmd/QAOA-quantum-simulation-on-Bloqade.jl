using SparseArrays, LinearAlgebra, Serialization
# Load the exact transitive dependencies pinned in ChenQAOA/Manifest.toml.
const K=Base.require(Base.PkgId(Base.UUID("0b1a1467-8014-51b9-945f-bf0ae24f4b77"),"KrylovKit"))
const J=Base.require(Base.PkgId(Base.UUID("682c06a0-de6a-54ab-a142-c8b1cf79cde6"),"JSON"))
BLAS.set_num_threads(1)
const path="Local-Q3_QAOA_GSM_CSM"
const data="../QAOA/data/"
const lines=readlines(joinpath(path,"instances_n12_inst20_16efd892.txt"))
const stats=J.parsefile(data*"state_stats.json")
const sched=[J.parsefile(data*"xfull_"*s*".json") for s in ("cold_tlannx_p20","gnn_eps0.2_r1")]
const Z=Float64[1-2*((s>>(i-1))&1) for s=0:4095,i=1:12]
function step(H,t,v)
    iszero(t) && return v
    w,info=K.exponentiate(H,-im*t,v;ishermitian=true,tol=1e-11,krylovdim=40)
    @assert info.converged==1
    w
end

# Pauli-Z convention: |g> has eigenvalue +1. Uniform preparation is pg=1/2.
function replay(job)
    i,b,r=job
    tag=b==1 ? "cold" : "gnn"
    folder,key=b==1 ? ("20_T30_K19_mean_om15.7","cold_start_tl_annx_S30x2P150_M2x30p1_GA1.0_I") : ("10_T30_K19_mean_ws0.2_wsE_om15.7","gnn_warmstart_tl_hyb_S30x2P150_M2x30p1")
    rec=deserialize(joinpath(path,"ckpt_tl_n12_S80_P"*folder,"t_i$(i)_$(key)_r$r.jls"))
    @assert sort(rec.src_insts)==setdiff(1:20,i)
    idx=findall(startswith("INSTANCE"),lines)[i]
    readrow(k,T)=parse.(T,split(lines[idx+k])[2:end])
    P=reshape(readrow(1,Float64),3,:)
    E=reshape(readrow(2,Int),2,:)
    w=readrow(3,Float64)
    pg=b==1 ? fill(0.5,12) : clamp.(readrow(4,Float64),0.2,0.8)
    W=[a==c ? 0. : 2π*862690/4/norm(P[:,a]-P[:,c])^6 for a=1:12,c=1:12]
    @assert maximum(abs.([W[a,c] for (a,c) in eachcol(E)]-w))<1e-10
    cut=sum(w[j]*(1 .-Z[:,a].*Z[:,c])/2 for (j,(a,c)) in enumerate(eachcol(E)))
    @assert abs(maximum(cut)-parse(Float64,split(split(lines[idx+5])[2],"=")[2]))<1e-10
    cut ./= maximum(cut)
    D=sum((Z*W).*Z,dims=2)[:]/2
    X=[sparse(1:4096,((0:4095).⊻(1<<(j-1))).+1,ones(4096)) for j=1:12]
    Y=[-im*spdiagm(Z[:,j])*X[j] for j=1:12]
    prep=spdiagm(D)+sum(asin(sqrt(pg[j]))*10*Y[j] for j=1:12)
    mix=spdiagm(D-15.7/2*Z*(2pg.-1))+sum(15.7*sqrt(pg[j]*(1-pg[j]))*X[j] for j=1:12)
    initial=step(prep,0.1,ComplexF64.(1:4096 .== 1))
    function calc(x)
        v=initial
        for (g,t) in eachcol(reshape(x,2,:))
            v=step(mix,t,exp.(-im*g*D).*v)
        end
        prob=abs2.(v)
        @assert abs(sum(prob)-1)<1e-8
        dot(cut,prob),sum(prob[cut.>1-1e-10])
    end
    rows=String[]
    for l in rec.layers
        p=l.p; x=l.xfull
        @assert length(x)==2p && minimum(x)>=0
        b==1 && @assert maximum(x[1:2:end])<=1
        a,o=calc(x)
        # Reconstruct the Hamiltonian actually selected by BloqadeKrylov at each
        # accumulated left endpoint. A missed mixer here continues the cost pulse.
        clocks=[0.;cumsum([0.1;abs.(x)])]
        t=0.0
        effective=zeros(length(x))
        for (j,h) in enumerate(diff(clocks))
            if j>1 && h>0
                actual=searchsortedlast(clocks,t)
                @assert 2<=actual<=length(x)+1
                effective[actual-1]+=h
            end
            t+=h
        end
        clock_ra=maximum(abs.(effective-x))<1e-13 ? a : first(calc(effective))
        # Diagnostic only. Consecutive diagonal phases commute; a terminal
        # diagonal phase preserves Z probabilities, not the state or noise.
        bounded=copy(effective)
        for k in 1:2:length(bounded)
            if bounded[k+1]==0
                if k+2<=length(bounded)
                    excess=max(0.0,bounded[k]-3π)
                    bounded[k]-=excess
                    bounded[k+2]+=excess
                else
                    bounded[k]=0
                end
            end
        end
        @assert maximum(bounded[1:2:end]) <= (b==1 ? 1 : 3π)+1e-12
        @assert maximum(bounded[2:2:end]) <= 2π/15.7+1e-12
        bounded_ra=bounded==effective ? clock_ra : first(calc(bounded))
        u=r==1 ? Float64.(sched[b][string(i)][string(p)]) : x
        sa,so=u==x ? (a,o) : calc(u)
        st=stats[tag][string(i)][string(p)]
        row=(tag,i,r,p,-l.ybest,a,o,0.1+sum(x),haskey(l.diag,:interp_win),get(l.diag,:n_pts,0),maximum(abs.(u-x)),sa,so,0.1+sum(u),st["ra"],st["popt"],st["T"],l.nev,clock_ra,bounded_ra)
        push!(rows,join(row,","))
    end
    return rows
end
println("tag,i,r,p,stored,raw,opt,time,interp,npts,dx,archive,apopt,at,sra,sopt,st,nev,clock_ra,bounded_ra")
jobs=[(i,b,r) for i in 1:20 for (b,r) in ((2,1),(2,2),(2,3),(1,1))]
results=Vector{Vector{String}}(undef,length(jobs))
Threads.@threads for j in eachindex(jobs)
    results[j]=replay(jobs[j])
end
for rows in results, line in rows
    println(line)
end
