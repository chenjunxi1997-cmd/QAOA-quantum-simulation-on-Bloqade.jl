include("core.jl")
verifylock("INPUT")
const ramp=64       # ns
const guard=50
const phaseY=round((π/2)/5e-7)*5e-7
const minslot=50
function layout3d(g)
    x=round.(10g.x)./10
    dist=[i==j ? Inf : norm(x[:,i]-x[:,j]) for i=1:g.n,j=1:g.n]
    J=K6./dist.^6
    want=2vec(sum(J,dims=2))
    # Reference implementation: static global high value and negative local
    # pattern; symmetric detuning guards at both ends have no transverse drive.
    glob=ceil(maximum(want)/2e-7)*2e-7
    span=glob-minimum(want)
    coeff=round.((glob.-want)./span,digits=6)
    programmed=glob.-span.*coeff
    @assert minimum(dist)>=5 && glob<=125 && minimum(programmed)>=0
    @assert all(0 .<= coeff .<=1) && span/.05<=1256 && glob/.05<=2500
    d=diagcost(J)
    for i=1:g.n
        h=(programmed[i]-want[i])/2
        @inbounds for k=0:length(d)-1
            d[k+1]+=h*(1-2*((k>>(i-1))&1))
        end
    end
    (;x,J,d,dist,glob,span,coeff,separated=minimum(J[g.W.>0])>maximum(J[g.W.==0]))
end
function discretize(h)
    # Areas: preparation pi/2; mixers 15.7*beta. The guard slots
    # are included in total T even though their Z-only action cancels.
    area=[π/2;15.7 .*h[2:2:end]]
    plateau=max.(minslot,ceil.(Int,1000 .*area./15.7).-ramp)
    peak=round.(1000 .*area./(plateau.+ramp)./.0004).*.0004
    widths=plateau.+2ramp
    excess=widths.-1000 .*[.1;h[2:2:end]]
    ideal=1000 .*h[1:2:end].-(excess[1:end-1]+excess[2:end])/2
    p=length(ideal)
    target=round(Int,1000*(.1+sum(h)))
    total=max(target,2guard+sum(widths)+minslot*p)
    @assert total<=3200
    slots=total-2guard-sum(widths)
    # Nearest feasible integer gaps for the specified sum; deterministic ties.
    left=-4000.;right=4000.
    for _=1:48
        a=(left+right)/2
        if sum(max.(minslot,ideal.+a))>slots
            right=a
        else
            left=a
        end
    end
    opt=max.(minslot,ideal.+left)
    gap=floor.(Int,opt)
    for j in sortperm(opt.-gap,rev=true)[1:slots-sum(gap)]
        gap[j]+=1
    end
    @assert sum(gap)+sum(widths)+2guard==total && minimum(gap)>=50
    @assert maximum(peak)<=15.8 && maximum(peak)/.064<=250
    residual=maximum(abs.(area.-peak.*(plateau.+ramp)./1000))
    @assert residual<5e-5
    (;gap,plateau,peak,total,residual)
end
function pulse(c)
    seg=Tuple{Float64,ComplexF64,ComplexF64}[]
    for l in eachindex(c.peak)
        l>1 && push!(seg,(c.gap[l-1]/1000,0.,0.))
        x=c.peak[l]*(l==1 ? cis(phaseY) : 1.)
        push!(seg,(.064,0.,x),(c.plateau[l]/1000,x,x),(.064,x,0.))
    end
    @assert abs(sum(first,seg)+.1-c.total/1000)<1e-10
    seg
end
function drive!(v,m,z,t)
    if abs(z)<1e-13
        @. v*=cis(-t*m.d)
        return
    end
    if imag(z)==0
        propagate!(v,m.d,fill(real(z)/2,m.n),[t],m.buf)
    else
        a=angle(z)
        @. v*=cis(-a*m.occ)
        propagate!(v,m.d,fill(abs(z)/2,m.n),[t],m.buf)
        @. v*=cis(a*m.occ)
    end
end
# CF4 factors for two Gauss nodes. Earlier effective field acts first.
function segment!(v,m,dt,a,b,incoming,bw,steps)
    slope=(b-a)/dt
    filter=bw>0
    tau=filter ? 1/(2π*bw) : 0.
    f(t)=filter ? a+slope*(t-tau)+(incoming-a+slope*tau)*exp(-t/tau) : a+slope*t
    if !filter && a==b
        drive!(v,m,a,dt)
    else
        h=dt/steps
        for k=1:steps
            x=f((k-.5-sqrt(3)/6)*h)
            y=f((k-.5+sqrt(3)/6)*h)
            c=(x+y)/2
            s=(y-x)/sqrt(3)
            drive!(v,m,c-s,h/2)
            drive!(v,m,c+s,h/2)
        end
    end
    f(dt)
end
function runpulse(g,m,c;bw=0.,refine=1)
    v=zeros(ComplexF64,length(g.C))
    v[1]=1.
    z=0.0im
    seg=pulse(c)
    bw>0 && push!(seg,(.1,0.,0.))
    for (dt,a,b) in seg
        if bw==0
            z=segment!(v,m,dt,a,b,z,0.,4refine)
        elseif dt>.25 && a==b
            z=segment!(v,m,.25,a,b,z,bw,32refine)
            z=segment!(v,m,dt-.25,a,b,z,bw,max(2,ceil(Int,(dt-.25)/.05))*refine)
        else
            z=segment!(v,m,dt,a,b,z,bw,ceil(Int,dt/.008)*refine)
        end
    end
    @assert abs(norm(v)-1)<1e-8
    Q(v,g.C)
end
function hw(g)
    a=layout3d(g)
    m=(;n=g.n,d=a.d,buf=zeros(ComplexF64,2length(g.C)),occ=count_ones.(0:length(g.C)-1))
    a,m
end
function getbest()
    verifylock("SEARCH")
    found=Dict{Tuple,Vector{SubString{String}}}()
    for r in rows("trace")
        k=Tuple(r[1:7])
        if !haskey(found,k) || parse(Float64,r[10])>parse(Float64,found[k][10])
            found[k]=r
        end
    end
    @assert length(found)==864
    [found[k] for k in sort(collect(keys(found)))]
end
function compare(g,best)
    io=IOBuffer()
    a,m=hw(g)
    for r in best
        r[1]==string(g.seed) || continue
        p=parse(Int,r[4])
        h=parse.(Float64,r[11:10+2p])
        c=discretize(h)
        q=runpulse(g,m,c)
        # Numerical audit on 1/3 of the programs; 10 MHz is a sensitivity scenario.
        check=r[6]=="FD"
        fine=check ? runpulse(g,m,c;refine=2) : ""
        band=g.n==10 ? runpulse(g,m,c;bw=10.) : ""
        twice=check && g.n==10 ? runpulse(g,m,c;bw=10.,refine=2) : ""
        put(io,r[1:10]...,c.total/1000,q,fine,band,twice,minimum(a.dist),a.glob,a.span,
            Int(a.separated),maximum(c.peak),c.residual,join(c.gap,"|"),join(c.plateau,"|"),join(c.peak,"|"))
    end
    String(take!(io))
end
function hardware()
    best=getbest()
    jobs=[Threads.@spawn compare(g,best) for g in graphs()]
    open(out*"/hardware.csv","w") do io
        println(io,"seed,n,f,p,mode,method,arm,eval,T,Q,Treal,compiled,fine,band,twice,dmin,detuning,span,sep,peak,areaerr,gaps,plateaus,amplitudes")
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            flush(io);println(i);flush(stdout)
        end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time hardware())
