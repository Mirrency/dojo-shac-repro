using Test, LinearAlgebra, StaticArrays, Random, FiniteDiff, Dojo

@testset "Capsule reference availability" begin
    @test isdefined(Dojo, :CapsuleCapsuleCollision)
end

const CQ = Dojo.Quaternion
const cz = SA[0.,0.,0.]
const cq = CQ(1.,0.,0.,0.)
cap(; op=cz,oc=cz,ap=cq,ac=cq,rp=.2,rc=.3,hp=1.,hc=1.) =
    Dojo.CapsuleCapsuleCollision{Float64,2,3,6}(op,oc,ap,ac,rp,rc,hp,hc)

@testset "Capsule signed distances and degeneracies" begin
    for (xp, expected) in [(SA[2.,0.,0.],1.5),(SA[.5,0.,0.],0.),(SA[.3,0.,0.],-.2),
                           (SA[2.,0.,3.],sqrt(8.)-.5)]
        c=cap()
        @test Dojo.distance(c,xp,cq,cz,cq) ≈ expected atol=1e-13
        n=Dojo.contact_normal(c,xp,cq,cz,cq)
        pp=Dojo.contact_point(:parent,c,xp,cq,cz,cq)
        pc=Dojo.contact_point(:child,c,xp,cq,cz,cq)
        @test pp-pc ≈ expected*vec(n) atol=1e-13
        @test norm(n) ≈ 1.
    end
    @test Dojo.distance(cap(hp=0.,hc=0.),SA[2.,0.,0.],cq,cz,cq) ≈ 1.5
    @test Dojo.distance(cap(hp=0.),SA[2.,0.,0.],cq,cz,cq) ≈ 1.5
    @test Dojo.distance(cap(),cz,cq,cz,cq) ≈ -.5
    @test_throws DomainError Dojo.contact_normal(cap(),cz,cq,cz,cq)
    @test_throws DomainError Dojo.∂contact_point∂x(:parent,:parent,cap(),SA[2.,0.,0.],cq,cz,cq)
    @test_throws ArgumentError Dojo.distance(cap(rp=-1.),SA[2.,0.,0.],cq,cz,cq)
    @test_throws ArgumentError Dojo.distance(cap(hc=-1.),SA[2.,0.,0.],cq,cz,cq)
    @test_throws ArgumentError Dojo.distance(cap(),SA[2.,0.,0.],CQ(0.,0.,0.,0.),cz,cq)
    @test_throws ArgumentError Dojo.contact_point(:bad,cap(),SA[2.,0.,3.],cq,cz,cq)
end

# Independent value oracle: nested one-dimensional convex minimizations using
# golden-section search, rather than the implementation's active-set enumeration.
function golden_min(f,a=0.,b=1.)
    for _=1:100
        l=a+(b-a)*.3819660112501051; r=a+(b-a)*.6180339887498949
        if f(l)<f(r); b=r; else; a=l; end
    end
    t=(a+b)/2
    min(f(0.), f(1.), f(t))
end
function independent_distance(c,xp,qp,xc,qc)
    endpoints(x,q,o,a,h) = (x+Dojo.vector_rotate(o+Dojo.vector_rotate(SA[0.,0.,-h/2],a),q),
                           x+Dojo.vector_rotate(o+Dojo.vector_rotate(SA[0.,0., h/2],a),q))
    a,b=endpoints(xp,qp,c.origin_parent,c.orientation_parent,c.height_parent)
    d,e=endpoints(xc,qc,c.origin_child,c.orientation_child,c.height_child)
    sqrt(golden_min(s->golden_min(t->sum(abs2,a+s*(b-a)-d-t*(e-d)))))-c.radius_parent-c.radius_child
end

@testset "Capsule independent numerical oracle and analytic derivatives" begin
    rng=MersenneTwister(4901)
    for i=1:24
        c=cap(op=SVector{3}(randn(rng,3)*.2),oc=SVector{3}(randn(rng,3)*.2),
              ap=CQ(randn(rng,4)...),ac=CQ(randn(rng,4)...),hp=i==1 ? 0. : 1.3,hc=i==2 ? 0. : .9)
        z=vcat(randn(rng,3),randn(rng,4),randn(rng,3),randn(rng,4))
        unpack(z)=(SVector{3}(z[1:3]),CQ(z[4:7]...),SVector{3}(z[8:10]),CQ(z[11:14]...))
        args=unpack(z)
        @test Dojo.distance(c,args...) ≈ independent_distance(c,args...) atol=2e-10
        for relative in (:parent,:child), (jac,cols) in ((:parent,1:7),(:child,8:14))
            fd=FiniteDiff.finite_difference_jacobian(t->Dojo.contact_point(relative,c,unpack(t)...),z)
            J=hcat(Dojo.∂contact_point∂x(relative,jac,c,args...),Dojo.∂contact_point∂q(relative,jac,c,args...))
            @test J ≈ fd[:,cols] atol=3e-6 rtol=3e-6
        end
        for (jac,cols) in ((:parent,1:7),(:child,8:14))
            fd=FiniteDiff.finite_difference_jacobian(t->[Dojo.distance(c,unpack(t)...)],z)
            J=hcat(Dojo.∂distance∂x(jac,c,args...),Dojo.∂distance∂q(jac,c,args...))
            @test J ≈ fd[:,cols] atol=3e-6 rtol=3e-6
            fdn=FiniteDiff.finite_difference_jacobian(t->vec(Dojo.contact_normal(c,unpack(t)...)),z)
            Jn=hcat(Dojo.∂contact_normal_transpose∂x(jac,c,args...),Dojo.∂contact_normal_transpose∂q(jac,c,args...))
            @test Jn ≈ fdn[:,cols] atol=3e-6 rtol=3e-6
            for (f,fx,fq) in ((Dojo.contact_tangent_one,Dojo.∂contact_tangent_one_transpose∂x,Dojo.∂contact_tangent_one_transpose∂q),
                              (Dojo.contact_tangent_two,Dojo.∂contact_tangent_two_transpose∂x,Dojo.∂contact_tangent_two_transpose∂q))
                fd=FiniteDiff.finite_difference_jacobian(t->vec(f(c,unpack(t)...)),z)
                @test hcat(fx(jac,c,args...),fq(jac,c,args...)) ≈ fd[:,cols] atol=3e-6 rtol=3e-6
            end
        end
    end
end

@testset "Capsule pose/data derivatives and symmetry" begin
    rng=MersenneTwister(49)
    for i=1:12
        z=vcat(randn(rng,3),randn(rng,4),randn(rng,3),randn(rng,4),randn(rng,6)*.15,
               randn(rng,8),[.2,.3,1.1,.8])
        function decode(z)
            c=cap(op=SVector{3}(z[15:17]),oc=SVector{3}(z[18:20]),ap=CQ(z[21:24]...),ac=CQ(z[25:28]...),
                  rp=z[29],rc=z[30],hp=z[31],hc=z[32])
            c,(SVector{3}(z[1:3]),CQ(z[4:7]...),SVector{3}(z[8:10]),CQ(z[11:14]...))
        end
        c,args=decode(z)
        J=Dojo.capsule_geometry_jacobian(c,args...)
        f = z -> begin
            cc,aa=decode(z)
            vcat(Dojo.distance(cc,aa...), Dojo.contact_point(:parent,cc,aa...),
                 Dojo.contact_point(:child,cc,aa...),vec(Dojo.contact_normal(cc,aa...)))
        end
        fd=FiniteDiff.finite_difference_jacobian(f,z)
        @test vcat(J.distance,J.parent,J.child,J.normal) ≈ fd atol=3e-6 rtol=3e-6
        reversed=cap(op=c.origin_child,oc=c.origin_parent,ap=c.orientation_child,ac=c.orientation_parent,
                     rp=c.radius_child,rc=c.radius_parent,hp=c.height_child,hc=c.height_parent)
        ra=(args[3],args[4],args[1],args[2])
        @test Dojo.distance(c,args...) ≈ Dojo.distance(reversed,ra...) atol=1e-12
        @test Dojo.contact_point(:parent,c,args...) ≈ Dojo.contact_point(:child,reversed,ra...) atol=1e-12
        @test Dojo.contact_normal(c,args...) ≈ -Dojo.contact_normal(reversed,ra...) atol=1e-12
        # Raw quaternion derivatives must annihilate the radial direction.
        @test norm(J.distance[:,4:7]*Dojo.vector(args[2])) < 1e-12
        @test norm(J.parent[:,21:24]*Dojo.vector(c.orientation_parent)) < 1e-12
    end
    @test_throws ArgumentError Dojo.distance(cap(rp=NaN),SA[2.,0.,3.],cq,cz,cq)
    @test_throws ArgumentError Dojo.∂distance∂x(:invalid,cap(),SA[2.,0.,3.],cq,cz,cq)
    @test_throws DomainError Dojo.capsule_geometry_jacobian(cap(hp=0.),SA[2.,0.,3.],cq,cz,cq)
    # Adjacent parallel ends lie exactly on an active-set transition.
    @test_throws DomainError Dojo.∂contact_point∂q(:parent,:parent,cap(),SA[2.,0.,1.],cq,cz,cq)
    # Normal aligned with x uses the y tangent axis, consistently in values/J.
    c=cap(hp=0.,hc=0.)
    @test Dojo.contact_tangent(c,SA[2.,0.,0.],cq,cz,cq) ≈ [0. 0. -1.; 0. -1. 0.]
    @test all(isfinite,Dojo.∂contact_tangent_one_transpose∂x(:parent,c,SA[2.,0.,0.],cq,cz,cq))
end

@testset "Capsule interior, parallel ends, and centerline crossing" begin
    xq=CQ(cos(pi/4),0.,sin(pi/4),0.)
    c=cap(hp=2.,hc=2.)
    xp=SA[0.,1.,0.]
    @test Dojo.distance(c,xp,cq,cz,xq) ≈ .5
    @test Dojo.contact_point(:parent,c,xp,cq,cz,xq) ≈ SA[0.,.8,0.] atol=1e-14
    @test Dojo.contact_point(:child,c,xp,cq,cz,xq) ≈ SA[0.,.3,0.] atol=1e-14
    J=Dojo.∂contact_point∂x(:parent,:parent,c,xp,cq,cz,xq)
    fd=FiniteDiff.finite_difference_jacobian(x->Dojo.contact_point(:parent,c,x,cq,cz,xq),xp)
    @test J ≈ fd atol=1e-7
    @test Dojo.distance(c,cz,cq,cz,xq) ≈ -.5 atol=1e-14
    @test_throws DomainError Dojo.contact_normal(c,cz,cq,cz,xq)
    # Unique closest endpoints on parallel, axially disjoint segments.
    xp=SA[2.,0.,4.]
    fd=FiniteDiff.finite_difference_jacobian(x->Dojo.contact_point(:parent,c,x,cq,cz,cq),xp)
    @test Dojo.∂contact_point∂x(:parent,:parent,c,xp,cq,cz,cq) ≈ fd atol=1e-7
    # A point capsule versus a sphere (both zero heights) has the sphere limit.
    c=cap(hp=0.,hc=0.)
    @test Dojo.∂distance∂x(:parent,c,SA[2.,0.,0.],cq,cz,cq) ≈ [1. 0. 0.]
    @test Dojo.∂distance∂q(:child,c,SA[2.,0.,0.],cq,cz,cq) ≈ zeros(1,4)
end
