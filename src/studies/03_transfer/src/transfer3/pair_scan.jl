include("testgrid.jl")
const subdir=out*"/pairs"
function readpairs()
    rows=lines("pairs/graphs")
    gs=NamedTuple[]
    for r in lines("pairs/frozen")
        n=parse(Int,r[2])
        W=zeros(n,n)
        J=zeros(n,n)
        for row in rows
            row[1]==r[1] && row[4]==r[4] || continue
            i,j=parse.(Int,row[6:7])
            W[i,j]=W[j,i]=parse(Float64,row[8])
            J[i,j]=J[j,i]=parse(Float64,row[9])
        end
        @assert abs(mean(W[W.>0])/.75-parse(Float64,r[5]))<1e-10
        push!(gs,(;seed=r[1]*","*r[4],n,s=parse(Float64,r[5]),J,W))
    end
    gs
end
function onepair(g)
    io=IOBuffer()
    scan(g,io)
    String(take!(io))
end
function simulate()
    gs=sort(readpairs(),by=g->g.n,rev=true)
    jobs=[Threads.@spawn onepair(g) for g in gs]
    open(subdir*"/grid.csv","w") do io
        println(io,"seed,condition,k,l,score")
        for j in jobs
            write(io,fetch(j))
            flush(io)
        end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && simulate()
