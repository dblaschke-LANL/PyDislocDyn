! standalone test suite for Fortran routines of pydislocdyn
! Author: Daniel N. Blaschke
! Copyright (c) 2018, Triad National Security, LLC. All rights reserved.
! Date: Mar. 25, 2026 - Nov. 25, 2026
module dislocdyn_checks
  use dislocdyn_parameters, only: sel, rzero
  implicit none (type,external)
  private
  character(*), parameter :: esc = achar(27), red = "[31m", green = "[32m", reset = "[0m"
  character(*), parameter :: passed = char(9)//esc//green//"PASSED"//esc//reset
  character(*), parameter :: failed = char(9)//esc//red//"FAILED"//esc//reset
  public :: testtrue, testequal, testequalarray, testzero, passed, failed
  contains
  subroutine testtrue(equal,string,count_pass,count_fail)
    logical, intent(in) :: equal
    integer, intent(inout) :: count_pass,count_fail
    character(*), intent(in) :: string
    if (equal) then
      count_pass = count_pass+1
      print*,"test " // string//": "//passed
    else
      count_fail = count_fail+1
      print*,"test " // string//": "//failed
    end if
  end subroutine testtrue
  subroutine testequal(A,B,n,m,string,tolerance,count_pass,count_fail)
  !  Check if two NxM matrices are equal (with some tolerance), and print 'test <string> PASSED/FAILED'
    integer, intent(in)  :: n, m
    real(kind=sel), intent(in)  :: tolerance
    real(kind=sel), dimension(n,m), intent(in)  :: A, B
    character(*), intent(in) :: string
    integer, intent(inout) :: count_pass,count_fail
    logical :: equal

    equal = all(abs(A-B) <= tolerance)
    if (equal) then
      count_pass = count_pass+1
      print*,"test " // string//": "//passed
    else
      count_fail = count_fail+1
      print*,"test " // string//": "//failed
    end if
  end subroutine testequal

  SUBROUTINE testequalarray(A,B,n,string,tolerance,count_pass,count_fail)
  !  Check if two arrays are equal (with some tolerance), and print 'test <string> PASSED/FAILED'
    integer, intent(in)  :: n
    real(kind=sel), intent(in)  :: tolerance
    real(kind=sel), dimension(n), intent(in)  :: A, B
    character(*), intent(in) :: string
    integer, intent(inout) :: count_pass,count_fail
    logical :: equal

    equal = all(abs(A-B) <= tolerance)
    if (equal) then
      count_pass = count_pass+1
      print*,"test " // string//": "//passed
    else
      count_fail = count_fail+1
      print*,"test " // string//": "//failed
    end if
  end subroutine testequalarray

  subroutine testzero(A,string,tolerance,count_pass,count_fail)
  ! check if A=0 (with some tolerance), and print 'test <string> PASSED/FAILED'
    real(kind=sel), intent(in)  :: tolerance, A
    character(*), intent(in) :: string
    integer, intent(inout) :: count_pass,count_fail
    call testequalarray([A],[0.d0],1,string,tolerance,count_pass,count_fail)
  end subroutine testzero
end module dislocdyn_checks

module dislocdyn_tests
  use dislocdyn_parameters, only: sel, pi
  use dislocdyn_checks, only: testzero, testtrue, testequal, testequalarray
  implicit none (type,external)
  private
  public :: test_disloc, test_readinput
  contains
    subroutine test_disloc(count_pass,count_fail)
      use dislocdyn_subroutines, only: computeEtot
      use dislocdyn_elasticconstants, only: unvoigt, checkvoigt, CheckReflectionSymmetry
      use dislocdyn_dislocations, only: disloc, phonondrag_opts, phonondrag
      integer, intent(inout) :: count_pass,count_fail
      type(disloc) :: Cu, Ti, Fe
      type(phonondrag_opts) :: dragopts
      real(sel) :: C2(3,3,3,3), C3(3,3,3,3,3,3), vlim_s, vlim_e, Millerv(3,4), v(3),vsound(3), anisidx, zener, soundinvariant
      real(sel), allocatable :: zeros(:), Etot(:), B(:,:), Btmp(:,:), vlim(:,:), vlim_tmp(:,:), vlim_low(:,:)
      logical :: istrue
      integer :: i, j
      ! in parts of this test we validate against results of the Python code PyDislocDyn
      Cu = disloc(sym="fcc",metal="Cu",rho=8960.d0,lat_a = [3.6146d-10,0.d0,0.d0])
!~       Cu%sym="cubic"; Cu%metal="Cu"; Cu%rho=8960.d0
!~       Cu%lat_a = [3.6146d-10,0.d0,0.d0]
      Cu%cij = [168.3d9, 121.2d9, 75.7d9]
      Cu%cijk = [-1271.d9, -814.d9, -50.d9, -3.d9, -780.d9, -95.d9]
      call Cu%init(Millerb=[0.5d0,0.5d0,0.d0],Millern0=[-1.d0,1.d0,-1.d0]) ! infers Cu%burgers from Millerb
!~       do i=1,6
!~         print*,Cu%C2(i,:)/1.d9
!~         print*,Cu%C3(2,i,:)/1.d9
!~       end do
      call testzero(Cu%rot(1,3,1)+Cu%rot(1,3,2)+0.81649658d0,"disloc_Cu_rot",1.d-6,count_pass,count_fail)
      call testzero(sum(Cu%C2)/1.d12-1.4592d0+sum(Cu%C3)/1.d12+33.402d0,"disloc_Cu_C2_C3",1.d-12,count_pass,count_fail)
      call unvoigt(Cu%C2,C2)
      call checkvoigt(C2,istrue)
      call testtrue(istrue,"disloc_Cu_checkvoigt_C2",count_pass,count_fail)
      call unvoigt(Cu%C3,C3)
      call checkvoigt(C3,istrue)
      call testtrue(istrue,"disloc_Cu_checkvoigt_C3",count_pass,count_fail)
      call testzero(Cu%Vc*1.d29-4.7225953240136d0,"disloc_Cu_Vc",1.d-6,count_pass,count_fail)
      call testzero(sum(Cu%theta)-pi/2.d0,"disloc_Cu_theta",1.d-6,count_pass,count_fail)
      call testzero(sum(Cu%lat_angles)-1.5d0*pi,"disloc_Cu_lat_angles",1.d-6,count_pass,count_fail)
      call testzero(dot_product(Cu%b,Cu%b)+dot_product(Cu%n0,Cu%n0)+dot_product(Cu%b,Cu%n0)+dot_product(Cu%t(:,1),Cu%b)-3.d0 &
             +dot_product(Cu%t(:,2),Cu%b)+1.d10*(Cu%burgers-3.6146d-10/sqrt(2.d0)),"disloc_Cu_b_n0_t",1.d-6,count_pass,count_fail)
      call Cu%anisotropy_index(anisidx)
      zener = 2.d0*Cu%cij(3)/(Cu%cij(1)-Cu%cij(2))
      call testzero(anisidx-sqrt(5.d0)*log((2.d0+3.d0*zener)*(3.d0+2.d0*zener)/(25.d0*zener)),"Cu_anisotropy-index",&
                    1.d-9,count_pass,count_fail)
      Cu%beta = 0.5d0
      call Cu%update_uij()
      allocate(zeros(Cu%nphi))
      zeros = 0.d0
      call testequalarray(Cu%uij(:,1,1,1)+Cu%uij(:,2,2,1)+Cu%uij(:,3,3,1),zeros,Cu%nphi,&
                          "disloc_Cu_uij-screw_zero-trace",1.d-12,count_pass,count_fail)
      allocate(Etot(Cu%ntheta),vlim(Cu%ntheta,3),vlim_low(Cu%ntheta,3))
      call Cu%update_elasticE(Etot)
      call testzero(sum(Etot)-0.22166413212d0,"disloc_Cu_elasticEtot",1.d-9,count_pass,count_fail)

      call phonondrag(B,Cu,[0.1d0,0.5d0])
      call testzero(sum(B)-0.0886125,"disloc_Cu_drag",1.d-5,count_pass,count_fail)
      call testtrue((CheckReflectionSymmetry(Cu%C2aligned(:,:,1)) .and. &
                .not.CheckReflectionSymmetry(Cu%C2aligned(:,:,Cu%ntheta))),"reflection-sym, Cu screw/edge",count_pass,count_fail)
      call Cu%computevcrit_screw(vlim_s)
      call Cu%computevcrit(vlim)
      call Cu%computevcrit(vlim_low,lowest_only=.true.)
      vlim_e = vlim(Cu%ntheta,1)
      call testzero(vlim_s+vlim_e-3825.924891d0 + sum(vlim)-16102.217647d0 + sum(vlim(:,1)-vlim_low(:,1)) + sum(vlim_low(2:,2:)), &
                    "disloc_Cu_vlim screw/edge", 1.d-6, count_pass, count_fail)
      call Cu%computesound([1.d0,1.d0,0.d0],vsound)
      call testzero(sum(vsound)-sqrt(0.5d0*(Cu%cij(1)-Cu%cij(2))/Cu%rho)-sqrt(Cu%cij(3)/Cu%rho)&
                    -sqrt((0.5d0*Cu%cij(1)+0.5d0*Cu%cij(2)+Cu%cij(3))/Cu%rho),"Cu_vsound",1.d-9,count_pass,count_fail)

      Ti = disloc(sym="hcp",metal="Ti",rho=4506.d0,lat_a = [2.9506d-10,0.d0,4.6835d-10])
      Ti%cij = [1.624d11, 9.2d10, 6.9d10, 1.807d11, 4.67d10]
      Ti%cijk = [-1.358d12, -1.105d12, 1.7d10, -1.62d11, -3.83d11, -2.63d11, 1.17d11, -2.306d12, -1.617d12, -3.83d11]
      Ti%ntheta = 3 ! test with one mixed disloc.
      call Ti%init(Millerb=[0.d0,1.d0,1.d0,0.d0], Millern0=[-1.d0,0.d0,1.d0,1.d0]) ! init with pyramidal slip
      call Ti%anisotropy_index(anisidx)
      call testzero(anisidx-0.075440166736d0,"Ti_anisotropy-index",1.d-9,count_pass,count_fail)
      call phonondrag(B,Ti,[0.5d0],options=dragopts)
      call testzero(sum(B)-0.0293866,"disloc_Tipyr_drag",1.d-5,count_pass,count_fail)
      soundinvariant = 0.d0
      call unvoigt(Ti%C2,C2)
      do i=1,3
        do j=1,3
          soundinvariant = soundinvariant + C2(i,j,i,j)
        end do
      end do
      Millerv = transpose(reshape([1.d0,0.d0,0.d0,0.d0, 0.d0,1.d0,-1.d0,0.d0, 0.d0,0.d0,0.d0,1.d0], [4,3])) ! 3 orthogonal vectors
      do i=1,3
        call Ti%Miller_to_Cart(Millerv(i,:),v=v) ! by default, Miller_to_Cart will normalize Cartesian vector v
        call Ti%computesound(v,vsound)
        soundinvariant = soundinvariant - sum(vsound**2)*Ti%rho ! see Fitzgerald 1967 for details on this relation
      end do
      call testzero(soundinvariant/Ti%rho,"Tipyr_vsound",1.d-7,count_pass,count_fail)
      call Ti%init(Millerb=[0.d0,1.d0,1.d0,0.d0], Millern0=[-1.d0,0.d0,1.d0,0.d0]) ! switch to prismatic slip
      call testtrue((CheckReflectionSymmetry(Ti%C2aligned(:,:,1)) .and. &
                CheckReflectionSymmetry(Ti%C2aligned(:,:,Ti%ntheta))),"reflection-sym, Ti screw/edge",count_pass,count_fail)
      call Ti%computevcrit_screw(vlim_s)
      call Ti%computevcrit_edge(vlim_e)
      deallocate(vlim,vlim_low)
      allocate(vlim(Ti%ntheta,3),vlim_low(Ti%ntheta,3))
      call Ti%computevcrit(vlim)
      call Ti%computevcrit(vlim_low,lowest_only=.true.,tolerance=1.d-3)
      call testzero(vlim_s+vlim_e-6014.271264d0 + sum(vlim)-33723.904944d0 + sum(vlim(:,1)-vlim_low(:,1)) + sum(vlim_low(2,2:)) + &
                    sum(vlim_low(2:,3)), "disloc_Tipris_vlimit", 1.d-6, count_pass, count_fail)

      Fe = disloc(sym="bcc",metal="Fe",rho=7870.d0,lat_a = [2.8665d-10,0.d0,0.d0],ntheta=99)
      Fe%cij = [226.0d9, 140.0d9, 116.0d9]
      call Fe%init(Millerb=[0.5d0,-0.5d0,0.5d0],Millern0=[1.d0,-1.d0,-2.d0])
      deallocate(vlim)
      allocate(vlim(Fe%ntheta,3),vlim_tmp(Fe%ntheta,3))
      Fe%vlim_minimizer = 1
      call Fe%computevcrit(vlim)
      call testzero((sum(vlim)-1199413.936164d0)/real(Fe%ntheta,sel),"disloc_Fe112_vlimit",1.d-6,count_pass,count_fail)
      ! compare minimizers used in vlim calcs
      Fe%vlim_minimizer = 2
      call Fe%computevcrit(vlim_tmp)
      call testzero(sum(abs(vlim-vlim_tmp))/real(Fe%ntheta,sel),"compare minimizers",1.d-6,count_pass,count_fail)
!~       vlim_tmp = vlim-vlim_tmp
!~       print*,count(vlim_tmp > 0),count(vlim_tmp < 0), count(vlim_tmp == 0),count(vlim_tmp > 1.d-7),count(vlim_tmp < -1.d-7)

      ! test init with negative theta
      Fe%ntheta = 5
      Fe%mu = 81.6d9
      Fe%lam = 115.5d9
      Fe%cijk = [-27.2d11,-6.08d11,-5.78d11,-8.36d11,-5.3d11,-7.2d11]
      call Fe%init(Millerb=[0.5d0,-0.5d0,0.5d0],Millern0=[1.d0,1.d0,0.d0],positive_theta = .false.)
      deallocate(vlim,vlim_low)
      allocate(vlim(Fe%ntheta,3),vlim_low(Fe%ntheta,3))
      call Fe%computevcrit(vlim)
      call Fe%computevcrit(vlim_low,lowest_only=.true.)
      deallocate(B,Etot)
      allocate(Etot(Fe%ntheta))
      Fe%beta = 0.5d0
      call Fe%update_uij()
      call Fe%update_elasticE(Etot)
      call testzero(sum(vlim)/1.d5 + sum(Etot) - 0.5059065d0 - 0.6158183d0 + sum(vlim(:,1)-vlim_low(:,1)) + sum(vlim_low(:,2:)), &
                    "disloc_Fe_neg-theta",1.d-5,count_pass,count_fail)
      dragopts%ntbase = 200
      dragopts%modes = [.true.,.false.,.false.,.true.]
      call phonondrag(B,Fe,[0.25d0],options=dragopts)
      dragopts%modes = [.false.,.true.,.true.,.false.]
      call phonondrag(Btmp,Fe,[0.25d0],options=dragopts)
      B = B + Btmp
      dragopts%modes = [.false.,.false.,.false.,.false.]
      call phonondrag(Btmp,Fe,[0.25d0],options=dragopts)
      B = B + Btmp
      call testzero(sum(B)-0.0846864,"disloc_Fe_drag_neg-theta",1.d-5,count_pass,count_fail)

    end subroutine test_disloc

    subroutine test_readinput(count_pass,count_fail)
      use dislocdyn_dislocations, only: disloc
      use dislocdyn_readinputfiles, only: inputdeck, read_inputdeck, read_materialfile
      integer, intent(inout) :: count_pass,count_fail
      type(disloc), allocatable :: disl
      type(inputdeck) :: sim_plan
      character(256) :: materialfile, instructionfile
      integer :: ios

      instructionfile = "testinstruct.toml"
      open(unit=20, file=trim(instructionfile), action="write", iostat=ios, status="replace")
      write(20,"(a)") 'sim_type = "vlimit"'
      write(20,"(a)") 'b = "0,0.5,0.5"'
      write(20,"(a)") 'n0 = "1,-1,1"'
      close(unit=20)
      if (ios /= 0) error stop "failed to write instructionfile 'testinstruct.toml'"

      materialfile = "testmaterial.toml"
      open(unit=21, file=trim(materialfile), action="write", iostat=ios, status="replace")
      write(21,"(a)") 'name = "Cu"'
      write(21,"(a)") 'sym = "cubic"'
      write(21,"(a)") "T = 300"
      write(21,"(a)") "rho = 8960"
      write(21,"(a)") new_line("a")//"[lattice]"
      write(21,"(a)") "a = 3.6146e-10"
      write(21,"(a)") new_line("a")//"[soec]"
      write(21,"(a)") 'cij = "1.683000e+11,1.212000e+11,7.570000e+10"'
      close(unit=21)
      if (ios /= 0) error stop "failed to write materialfile 'testmaterial.toml'"

      allocate(disl)
      call read_materialfile(materialfile,disl)
      call read_inputdeck(instructionfile,sim_plan,disl%sym)
      call testzero(sum(disl%cij)-365200000000.0d0+sum(sim_plan%b)-1.0d0,"readfiles",1.d-5,count_pass,count_fail)

    end subroutine test_readinput
end module dislocdyn_tests

program runtests
  use, intrinsic :: iso_fortran_env, only : output_unit
  use dislocdyn_parameters, only: sel, pi, version
  use dislocdyn_utilities, only : ompinfo, linspace, operator(.cross.), operator(.inv.), trapz, cumtrapz
  use dislocdyn_elasticconstants, only: unvoigt, checkvoigt, elasticC2
  use dislocdyn_checks, only: testzero, testtrue, testequal, testequalarray, passed, failed
  use dislocdyn_tests, only: test_disloc, test_readinput
  implicit none (type,external)

  real(kind=sel) :: tmpintegral, array1(5),array2(5)
  real(kind=sel), dimension(3,3) :: A, B, one=reshape([1.d0,0.d0,0.d0,0.d0,1.d0,0.d0,0.d0,0.d0,1.d0],[3,3])
  real(sel) :: a4(3,3,3,3), a6(3,3,3,3,3,3), b1(6), b2(6,6), b3(6,6,6), xtric(21), n(3), m(3), t(3)
  real(kind=sel), allocatable, dimension(:) :: x, func, integral
  logical :: istrue
  integer :: resol, nthreads, count_fail=0, count_pass=0, start_time, finish_time, countrate
  character(32) :: exe_name
  resol = 10000
  allocate(x(resol), func(resol), integral(resol))
  call system_clock(start_time,countrate)

  ! check for openmp
  call get_command_argument(0, exe_name)
  write(output_unit,"(*(g0))") "Testing dislocdynlib version ", version
  call ompinfo(nthreads)
  if (nthreads>0) then
    write(output_unit,"(*(g0))") trim(exe_name), " compiled with openmp support, using ",nthreads," threads"
  else
    write(output_unit,"(*(g0))") trim(exe_name), " compiled without openmp support"
    nthreads = 1
  end if

  ! test linspace
  array1 = linspace(0.2d0,1.d0,5)
  array2 = [0.2d0,0.4d0,0.6d0,0.8d0,1.d0]
  call testequalarray(array1,array2,5,"linspace",1.d-15,count_pass,count_fail)

  ! test cumtrapz / trapz
  x = linspace(1.d-15, 100.d0, resol)
  func(:) = sin(pi*x(:)/25.d0) + x(:)**3 / (exp(x(:))-1.d0)
  integral = cumtrapz(func,x,resol)
  call testzero(pi**4/15.d0 - integral(resol),"cumtrapz",1.d-6,count_pass,count_fail)
  tmpintegral = trapz(func,x,resol)
  call testzero(tmpintegral - integral(resol),"trapz",1.d-12,count_pass,count_fail)

  ! test inv
  CALL RANDOM_NUMBER(A)
  B = .inv. A
  call testequal(one,matmul(A,B),3,3,"inv",1.d-12,count_pass,count_fail)

  ! test cross
  n = [1.1d0,2.2d0,-3.3d0]
  m = [3.0d0,0.0d0,1.0d0]
  t = n.cross.m
  call testzero(dot_product(t,m)+dot_product(n,t),"cross",1.d-12,count_pass,count_fail)

  ! test voigt
  call random_number(A)
  A = A+transpose(A)
  call checkvoigt(A,istrue)
  call testtrue(istrue,"checkvoigt_2D",count_pass,count_fail)
  call random_number(b2)
  call unvoigt(b2,a4)
  call checkvoigt(a4,istrue)
  call testtrue(istrue,"checkvoigt_4D",count_pass,count_fail)
  call random_number(b3)
  call unvoigt(b3,a6)
  call checkvoigt(a6,istrue)
  call testtrue(istrue,"checkvoigt_6D",count_pass,count_fail)
  call random_number(b1)
  call checkvoigt(b1,istrue)
  call testtrue(.not. istrue,"checkvoigt_asym (intended error printing in above line)",count_pass,count_fail)

  ! test C2
  xtric = linspace(1.d0,21.d0,21)
  call elasticC2(xtric,"tric",b2)
  call testtrue(abs(sum(xtric)*2.d0-76.d0-sum(b2))<1.d-18,"elasticC2_tric",count_pass,count_fail)

  call test_disloc(count_pass,count_fail)
  call test_readinput(count_pass,count_fail)

  call system_clock(finish_time)
  print*,"------------------------------------------------------------"
  if (count_fail>0) then
    print*,"SUMMARY:", count_pass,passed//" and ",count_fail,failed
  else
    print*,"SUMMARY:", count_pass,passed//" and ",count_fail," failed"
  end if
  print*,"time: ",real(finish_time-start_time)/real(countrate), "s"

  if (count_fail>0) error stop "some tests failed"

end program runtests
