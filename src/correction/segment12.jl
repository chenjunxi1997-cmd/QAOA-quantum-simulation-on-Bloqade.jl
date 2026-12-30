using SparseArrays, LinearAlgebra, Serialization, SHA
const K=Base.require(Base.PkgId(Base.UUID("0b1a1467-8014-51b9-945f-bf0ae24f4b77"),"KrylovKit"))
const input=joinpath(@__DIR__,"..","..","data","inputs","instances_n12_inst20_16efd892.txt")
const dataset=readlines(input)
const root="out_quantum_fix_v1"
const libmix=abspath(root,"mix12.so")
const Z=Float64[1-2*((s>>(i-1))&1) for s=0:4095,i=1:12]
const X=[sparse(1:4096,((0:4095).⊻(1<<(j-1))).+1,ones(4096)) for j=1:12]
const Y=[-im*spdiagm(Z[:,j])*X[j] for j=1:12]
BLAS.set_num_threads(1)
function graph12(i)
    idx=findall(startswith("INSTANCE"),dataset)[i]
    row(k,T)=parse.(T,split(dataset[idx+k])[2:end])
    atoms=Tuple.(eachcol(reshape(row(1,Float64),3,:)))
    edges=Tuple.(eachcol(reshape(row(2,Int),2,:)))
    weights=row(3,Float64)
    W=[a==b ? 0. : 2π*862690/4/norm(collect(atoms[a]).-atoms[b])^6 for a=1:12,b=1:12]
    @assert maximum(abs.([W[a,b] for (a,b) in edges]-weights))<1e-10
    cut=sum(weights[j]*(1 .-Z[:,a].*Z[:,b])/2 for (j,(a,b)) in enumerate(edges))
    cmax=maximum(cut)
    @assert abs(cmax-parse(Float64,split(split(dataset[idx+5])[2],"=")[2]))<1e-10
    D=vec(sum((Z*W).*Z,dims=2))/2
    (;inst=i,atoms,edges,weights,n_atoms=12,total_w=sum(weights),cmax,best_p_gnn=row(4,Float64),D,cut=cut/cmax)
end
function kry(H,t,v)
    t==0 && return v
    w,info=K.exponentiate(H,-im*t,v;ishermitian=true,tol=1e-11,krylovdim=40)
    @assert info.converged==1
    w
end
function model(g,c,eps,sg)
    e=max(eps,1e-6)
    p=c=="gnn_warmstart" ? clamp.(g.best_p_gnn,e,1-e) : fill(.5,12)
    diag=g.D+sg*7.85*(Z*(2p.-1))
    drive=15.7*sqrt.(p.*(1 .-p))
    prep=spdiagm(g.D)+sum(asin(sqrt(p[j]))*10*Y[j] for j=1:12)
    v=kry(prep,.1,ComplexF64.(1:4096 .== 1))
    (;v,diag,drive,R=maximum(abs,diag)+sum(abs,drive))
end
function evaluator(g,c,eps,sg)
    m=model(g,c,eps,sg)
    # Reuse only the exactly equal prefix of the previous schedule.
    history=Vector{Float64}()
    states=[m.v]
    work=zeros(ComplexF64,8192)
    function score(x)
        @assert iseven(length(x)) && all(isfinite,x)
        q=length(x)÷2
        k=0
        while k<q && 2k<length(history) && history[2k+1]==x[2k+1] && history[2k+2]==x[2k+2]
            k+=1
        end
        while length(states)<=q
            push!(states,similar(m.v))
        end
        for l=k+1:q
            γ,β=abs(x[2l-1]),abs(x[2l])
            w=states[l+1]
            @. w=cis(-γ*g.D)*states[l]
            n=ccall((:mix12,libmix),Cint,(Ptr{ComplexF64},Ptr{Float64},Ptr{Float64},Cdouble,Cdouble,Ptr{ComplexF64}),
                    w,m.diag,m.drive,m.R,β,work)
            n<0 && error("mixer series failed")
        end
        copyto!(resize!(history,length(x)),x)
        v=states[q+1]
        @assert abs(sum(abs2,v)-1)<1e-9
        -sum(abs2(v[j])*g.cut[j] for j in eachindex(v))
    end
end
function reference(g,c,eps,sg)
    m=model(g,c,eps,sg)
    H=spdiagm(m.diag)+sum(m.drive[j]*X[j] for j=1:12)
    function replay(x)
        v=m.v
        for (γ,β) in eachcol(reshape(x,2,:))
            v=kry(H,abs(β),cis.(-abs(γ).*g.D).*v)
        end
        P=abs2.(v)
        @assert abs(sum(P)-1)<1e-9
        (ra=dot(P,g.cut),popt=sum(P[g.cut.>1-1e-10]),T=.1+sum(abs,x))
    end
end
