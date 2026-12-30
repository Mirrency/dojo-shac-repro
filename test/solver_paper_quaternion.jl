using Test, Dojo, LinearAlgebra
@testset "Paper quaternion tangent update" begin
    @test isdefined(Dojo,:paper_orientation_candidate)
    if isdefined(Dojo,:paper_orientation_candidate)
        q=Dojo.axis_angle_to_quaternion([.2,-.1,.3]);w=Dojo.SVector(.8,-.4,.2)
        d=Dojo.SVector(.3,.9,-.6);dt=.05;h=1e-5
        wp=Dojo.paper_orientation_candidate(q,w,d,dt,h)
        wm=Dojo.paper_orientation_candidate(q,w,d,dt,-h)
        @test (wp-wm)/(2h) ≈ d rtol=1e-8
        wn=Dojo.paper_orientation_candidate(q,w,d,dt,.8)
        @test norm(Dojo.vector(Dojo.next_orientation(q,wn,dt))) ≈ 1.
        qbase=Dojo.next_orientation(q,w,dt)
        M=Dojo.LVᵀmat(qbase)'*Dojo.rotational_integrator_jacobian_velocity(q,w,dt)
        psi=.8M*d
        expected=qbase*Quaternion(sqrt(1-dot(psi,psi)),psi...)
        @test Dojo.vector(Dojo.next_orientation(q,wn,dt)) ≈ Dojo.vector(expected)
        @test Dojo.paper_orientation_candidate(q,w,d,dt,0.)==w
        @test Dojo.paper_orientation_candidate(q,w,1000d,dt,1.)===nothing
    end
end
