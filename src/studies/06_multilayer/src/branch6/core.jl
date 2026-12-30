using LinearAlgebra, Statistics, SHA
BLAS.set_num_threads(1)
const out="out_quantum_stage6"
function frozen(file,digest)
    t=read(joinpath(@__DIR__,"../branch5",file*".jl"),String)
    @assert bytes2hex(sha256(t))==digest
    t
end
let t=frozen("core","584fb495172d737cd27fa3133db210394f0680a2203c178a4cb1fce7b520854d")
    include_string(Main,t[first(findfirst("const lib=",t)):first(findfirst("total(g,p)",t))-1],@__FILE__)
    include_string(Main,t[first(findfirst("function ranges",t)):first(findfirst("function locked",t))-1])
end
const bank=rows("bank")
@assert hexfile(out*"/bank.csv")==bankhash
function template(g,p,arm)
    r=only(filter(r->r[1]==string(p) && r[2]==(arm=="B" ? "B" : "A"),bank))
    x=parse.(Float64,r[5:4+2p])
    x[1:2:end] ./= g.s
    x
end
function seal(id,names)
    open(out*"/"*id*".sha256","w") do io
        for f in names
            println(io,hexfile(out*"/"*f*".csv"),"  ",f,".csv")
        end
    end
end
function verifylock(id)
    for line in readlines(out*"/"*id*".sha256")
        digest,name=split(line)
        @assert hexfile(out*"/"*name)==digest
    end
end
