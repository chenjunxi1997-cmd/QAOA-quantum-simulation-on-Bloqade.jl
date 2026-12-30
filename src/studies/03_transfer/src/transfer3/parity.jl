# Exploratory fixed probe, independent of all peak fits. Negative offset
# is a mathematical change of frame; the laboratory cost time is positive.
include("pair_scan.jl")
function probe(g)
    m=init(g.J,fill(.5,g.n))
    coeff=normcut(g.W)
    a=g.W.>0
    w=mean(g.W[a])
    tau=π/(2w)
    delta=diagcost(g.J-w*a)
    offset=-.35/g.s
    beta=.75π/15.7
    mask=(-1.0).^vec(sum(a,dims=1))
    function evalphase(phase,x)
        v=m.v.*cis.(-phase)
        propagate!(v,m.mix,x,[beta],m.buf)
        @assert abs(sum(abs2,v)-1)<1e-9
        Q(v,coeff)
    end
    lab=evalphase((tau+offset)*m.d,m.x)
    res=offset*m.d+tau*delta
    rhs=evalphase(res,m.x.*mask)
    omitted=evalphase(offset*m.d,m.x.*mask)
    allminus=evalphase(res,-m.x)
    @assert abs(lab-rhs)<1e-10
    (g.seed,lab,rhs,omitted,allminus,abs(lab-rhs),lab-allminus)
end
function testparity()
    jobs=[Threads.@spawn probe(g) for g in readpairs()]
    open(subdir*"/parity.csv","w") do io
        println(io,"seed,condition,lab,rotated,noresidual,allminus,absolute_error,mask_effect")
        for t in jobs
            println(io,join(fetch(t),","))
        end
    end
end
testparity()
