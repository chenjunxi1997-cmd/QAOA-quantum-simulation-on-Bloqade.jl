include("run.jl")
const out2=dest*"/follow"
const newdata=deserialize(out2*"/graphs.jls")
@assert isempty(intersect([g.seed for g in dataset],[g.seed for g in newdata]))
# i<[B,O]> / unit interaction time for the ideal state after cost.
function response(W,J,cmax,g,t)
    n=size(J,1)
    s,c=sincos(t)
    a=.5+sin(2t)/(4t)
    m=s^2/(2t)
    cz=a*s-m*c
    cy=m*s-(1-a)*c
    A=(2a-1)*s*c+m*(s^2-c^2)
    total=0.
    for i=1:n
        xi=prod(cos(2g*J[i,k]) for k=1:n)
        for j=1:n
            W[i,j]==0 && continue
            # Directed pair counts each endpoint of the scored edge once.
            term=A*J[i,j]*xi
            for k=1:n
                (k==i || k==j) && continue
                P=Q=R=U=V=1.
                pp=pm=mp=mm=1.
                for l=1:n
                    (l==i || l==j || l==k) && continue
                    u,v=2g*J[i,l],2g*J[j,l]
                    P*=cos(u)
                    Q*=cos(u+v)
                    R*=cos(v-u)
                    w=2g*J[k,l]
                    U*=cos(u+w)
                    V*=cos(w-u)
                    pp*=cos(u+v+w)
                    pm*=cos(u+v-w)
                    mp*=cos(u-v+w)
                    mm*=cos(u-v-w)
                end
                xzz=-sin(2g*J[i,j])*sin(2g*J[i,k])*P
                xyz=(sin(2g*(J[j,k]+J[i,k]))*Q+sin(2g*(J[j,k]-J[i,k]))*R)/2
                xzy=(sin(2g*(J[k,j]+J[i,j]))*U+sin(2g*(J[k,j]-J[i,j]))*V)/2
                xyy=(-pp+pm+mp-mm)/4
                term+=J[i,k]*(cz*(c*xzz+s*xyz)+cy*(c*xzy+s*xyy))
            end
            total-=W[i,j]*term/cmax
        end
    end
    total
end
function testderivative(g)
    J=g.F
    D=diagcost(J)
    w=diagcost(g.W)
    C=cut(w)
    cmax=(w[1]-minimum(w))/2
    for a in (.37,1.56), t in (.6π,.9π)
        h=1e-4
        function evalmix(u)
            v=cis.(-a.*D)./sqrt(length(D))
            m=model(u.*D)
            evolve!(m,v,omega/2,t/omega)
            score(v,C)
        end
        numerical=(evalmix(h)-evalmix(-h))/(2h)
        exact=t/omega*response(g.W,J,cmax,a,t)
        @assert abs(exact-numerical)<1e-8 (exact,numerical)
        println("derivative absolute error ",abs(exact-numerical))
    end
end
function forecasts(gs,folder=out2)
    open(folder*"/forecast.csv","w") do io
        line(io,"seed,k,l,shift,comm")
        for g in gs
            w=diagcost(g.W)
            cmax=(w[1]-minimum(w))/2
            for (k,l) in grid
                a=k/10/g.s+.05
                t=l*π/10
                b=t/omega
                shifted=formula(g.W,g.F,cmax,a+b/2,t)
                comm=formula(g.W,g.F,cmax,a,t)+b*response(g.W,g.F,cmax,a,t)
                line(io,g.seed,k,l,shifted,comm)
            end
        end
    end
end
function evaluate(g)
    C=cut(diagcost(g.W))
    ce=cut(diagcost(g.F.*(g.W.>0)))
    m=model(diagcost(g.F))
    v=similar(m.v)
    vals=String[]
    for (k,l) in grid
        step!(m,v,m.v,k/10/g.s,l*π/10/omega)
        push!(vals,join((g.seed,k,l,score(v,C)),","))
    end
    io=IOBuffer()
    for pol in (:fixed,:scale,:adaptive)
        search(g,m,C,ce,pol,true,io,"full")
    end
    x=schedule(g.s)
    ref=score(path!(m,v,x),C)
    vals,String(take!(io)),join((g.seed,g.n,g.f,g.s,ref,sum(x)+.1),",")
end
function study()
    @assert length(newdata)==30
    for g in dataset[[1,13,25,33,41,45]]
        testderivative(g)
    end
    forecasts(newdata)
    tasks=[Threads.@spawn evaluate(g) for g in newdata]
    results=fetch.(tasks)
    open(out2*"/observed.csv","w") do io
        line(io,"seed,k,l,score")
        for (vals,_,_) in results
            foreach(x->line(io,x),vals)
        end
    end
    open(out2*"/opt.csv","w") do io
        line(io,headers[2][2])
        for (_,content,_) in results
            write(io,content)
        end
    end
    open(out2*"/reference.csv","w") do io
        line(io,"seed,n,family,scale,ref,T")
        for (_,_,row) in results
            line(io,row)
        end
    end
end
if abspath(PROGRAM_FILE)!=(@__FILE__)
    nothing
elseif ARGS==["calibration"]
    forecasts(dataset,dest)
else
    study()
end
