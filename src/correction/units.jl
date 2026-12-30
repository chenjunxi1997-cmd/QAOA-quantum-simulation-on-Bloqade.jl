# The manuscript propagator uses micrometres directly. Check compatibility
# with the separate bo_study convention on a dimensionless copy only.
using Statistics, Printf, Test
include("segment12.jl")
text=read("bo_study.jl",String)
function part(start,stop)
    a=first(findfirst(start,text))
    b=first(findnext(stop,text,a))
    include_string(Main,text[a:prevind(text,b)])
end
part("function validate_weights(","function apply_mix!(")
part("const _SCALE_WARNED =","function prep_state(")
ENV["QAOA_SCALE_STRICT"]="1"
ENV["QAOA_WEIGHT_STRICT"]="1"
@testset "units and weighted cut" begin
    for i=1:20
        g=graph12(i)
        P=Matrix(reduce(hcat,collect.(g.atoms))')
        d=mean(norm(P[j,:]-P[k,:]) for (j,k) in g.edges)
        @test d>3
        @test validate_weights(P/d,g.edges,g.weights)[2]<1e-10
        pb=Prob(P/d,g.edges,g.weights)
        @test check_atom_scale(pb,d)===nothing
        @test abs(pb.cmax-g.cmax)<1e-10
        @test maximum(abs.(pb.cut/pb.cmax-g.cut))<1e-10
        if i==1
            @test_throws ErrorException check_atom_scale(Prob(P,g.edges,g.weights),d)
            @test !validate_weights(P/d,g.edges,reverse(g.weights))[1]
        end
    end
end
