# Recompute the paper grids. Equally spaced beta values permit repeated
# powers of one short mixer step. Validate each last column against Krylov.
include("segment12.jl")
const outdir=joinpath(root,"landscape")
mkpath(outdir)
function grid(i,label,p)
    file=joinpath(outdir,"$(label)_$(i)_$p.bin")
    isfile(file) && return
    g=graph12(i)
    warm=label=="warm"
    m=model(g,label=="cold" ? "cold_start" : "gnn_warmstart",label=="cold" ? 0. : .2,warm ? -1. : 1.)
    H=spdiagm(m.diag)+sum(m.drive[j]*X[j] for j=1:12)
    v=m.v
    if p>1
        z=deserialize(joinpath(root,label,(warm ? "tl_hyb_0" : "tl_annx_1")*"_$(i)_1.jls"))
        x=z.layers[p].xfull
        for (γ,β) in eachcol(reshape(x[1:end-2],2,:))
            v=kry(H,β,cis.(-γ*g.D).*v)
        end
    end
    work=zeros(ComplexF64,8192)
    B=2π/15.7; dt=B/80
    vals=zeros(81,181)
    for (j,γ) in enumerate(range(0,3π,length=181))
        v0=cis.(-γ*g.D).*v
        w=copy(v0)
        vals[1,j]=dot(abs2.(w),g.cut)
        for k=2:81
            n=ccall((:mix12,libmix),Cint,(Ptr{ComplexF64},Ptr{Float64},Ptr{Float64},Cdouble,Cdouble,Ptr{ComplexF64}),
                    w,m.diag,m.drive,m.R,dt,work)
            @assert n>=0
            vals[k,j]=sum(abs2(w[q])*g.cut[q] for q in eachindex(w))
        end
        @assert norm(w-kry(H,B,v0))<=1e-8
    end
    write(file*".tmp",vals)
    mv(file*".tmp",file)
    println(label," ",i," ",p," ",vals[1,1]," ",maximum(vals));flush(stdout)
end
for label in ARGS
    if label=="shallow"
        for i=1:20, name in ("cold","warm")
            grid(i,name,1)
        end
        grid(1,"plus02",1)
    else
        for p in (label=="warm" ? (3,10) : (10,20))
            grid(1,label,p)
        end
    end
end
