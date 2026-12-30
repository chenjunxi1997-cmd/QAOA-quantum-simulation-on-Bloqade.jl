# Secondary check. Hold layers 2-5 fixed between the two grid maxima.
# A final pure-cost segment pads the clock; it cannot change any ideal cut.
include("physics.jl")
function compare(g)
    rows=split.(readlines(dest*"/runs/$(g.seed)_grid"),',')
    function peak(short)
        q=argmax(r->parse(Float64,r[4]),filter(r->(parse(Int,r[2])<=10)==short,rows))
        [parse(Int,q[2])/(10g.s),parse(Int,q[3])*π/(10omega)],parse(Float64,q[4])
    end
    A,sa=peak(true)
    B,sb=peak(false)
    suffix=schedule(g.s)[3:end]
    factor=min(1.,(5.1-max(sum(A),sum(B))-sum(suffix[2:2:end]))/sum(suffix[1:2:end]))
    @assert factor>0
    suffix[1:2:end].*=factor
    c=cut(diagcost(g.W))
    m=model(diagcost(g.F))
    function trajectory(h,initial)
        x=[h;suffix]
        v=copy(m.v)
        out=Float64[]
        for (a,b) in eachcol(reshape(x,2,:))
            step!(m,v,v,a,b)
            push!(out,score(v,c))
        end
        pad=max(0.,5.1-sum(x))
        step!(m,v,v,pad,0.)
        @assert abs(out[1]-initial)<1e-10
        @assert abs(out[5]-score(v,c))<1e-10 && abs(sum(x)+pad-5.1)<1e-10
        [pad;out]
    end
    (g.seed,factor,trajectory(A,sa)...,trajectory(B,sb)...)
end
function test()
    jobs=[Threads.@spawn compare(g) for g in dataset]
    open(dest*"/suffix.csv","w") do io
        line(io,"seed,factor,padA,A1,A2,A3,A4,A5,padB,B1,B2,B3,B4,B5")
        for t in jobs
            line(io,fetch(t)...)
        end
    end
end
test()
