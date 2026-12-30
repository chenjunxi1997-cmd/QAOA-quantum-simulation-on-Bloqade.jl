using SHA, Serialization, LinearAlgebra, Statistics, Random
BLAS.set_num_threads(1)
const orig=read("r3g_sge_integrated.jl",String)
@assert bytes2hex(sha256(orig))=="b10ef030c02ff4dbfbdcf0409499c022713a6fc1ba95c17c4f8867de2e3a8ab7"
function extract(src,name)
    pos=first(findfirst(name,src))
    include_string(Main,src[pos:last(findnext("\nend\n",src,pos))])
end
include_string(Main,orig[first(findfirst("struct LGNNParams",orig)):last(findnext("\nend\n",orig,first(findfirst("function lgnn_forward(",orig))))])
for name in ("weighted_node_degree","gnn_infer_weighted")
    extract(orig,"function "*name*"(")
end
const prior="Local-Q3_QAOA_GSM_CSM/gnn_prior_target3d_n12_full_clean20_zygote.jls"
@assert bytes2hex(sha256(read(prior)))=="59dc4f19e24010b2a85c1e790a17f2769ab18effc10a6dd2fd9b2945e11b91af"
const params=deserialize(prior)
function checknetwork()
    lines=readlines("Local-Q3_QAOA_GSM_CSM/instances_n12_inst20_16efd892.txt")
    errors=Float64[]
    for k in findall(startswith("INSTANCE"),lines)
        row(idx,T)=parse.(T,split(lines[k+idx])[2:end])
        edges=Tuple.(eachcol(reshape(row(2,Int),2,:)))
        p,_=gnn_infer_weighted(params,edges,row(3,Float64),12)
        push!(errors,maximum(abs.(p-row(4,Float64))))
    end
    println("original GNN check ",length(errors)," max error ",maximum(errors))
    @assert length(errors)==20 && maximum(errors)<1e-8
end
checknetwork()
