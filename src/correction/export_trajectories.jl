# Run on trusted, locally generated Phase 1 checkpoints only, from the project root.
using Serialization, Statistics
length(ARGS)==2 || error("Usage: export_trajectories.jl INPUT_ROOT DEST_DIR")
base, dest = ARGS
mkpath(dest)
for label in ("warm","cold")
    rows=readlines(joinpath(base,"noise_"*label*".csv"))[2:end]
    out=joinpath(dest,label*".bin")
    open(out,"w") do io
        for line in rows
            c=split(line,",")
            k,i,p,m,s=c[1:5]
            @assert k==label && parse(Int,c[6])==300
            f=joinpath(base,"noise_"*label,join((i,p,m,s),"_")*".jls")
            z=deserialize(f)
            @assert z.digest==c[end]
            a=z.row
            @assert (a.inst,a.rep,a.p,a.model,a.scale,a.label)==(parse(Int,i),1,parse(Int,p),m,parse(Float64,s),label)
            for (arr,column) in ((a.ra,10),(a.raro,12))
                @assert length(arr)==300 && all(isfinite,arr)
                @assert abs(mean(arr)-parse(Float64,c[column]))<1e-12
                @assert abs(std(arr)/sqrt(300)-parse(Float64,c[column+1]))<1e-12
                write(io,htol.(reinterpret(UInt64,Float64.(arr))))
            end
        end
    end
    println(label," ",length(rows)," cells checked")
end
