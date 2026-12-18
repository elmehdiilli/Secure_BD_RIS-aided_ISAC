function out = sec_isac_bd_ris_optimized_manopt_unitary_crlb_v4_fast( ...
    Nsim,Nt,Nr,N,Nx,J,I,Delta,lambda_,Krice,RCS, ...
    radius_U,radius_E,radius_R,phi_U,phi_E,phi_R, ...
    snr_th_dl_user,snr_th_dl_eve,var_noise_user,var_noise_eve,Pmax,cfg)
% FAST CPU implementation of the supplied corrected v4 (not a new algorithm).
% Preserves R0=w0*w0', constraints, AL resets/updates, budgets and rank-one evaluation.
% Uses bounded pagemtimes batches and a per-AL-subproblem last-point cache.
% MATLAB releases without pagemtimes fall back to the original loop kernels.
% Floating-point summation order differs, so bitwise-identical AO paths are not promised.
% cfg.checkOnly=true additionally compares fast kernels against the original loops.
% v4: v3 feasible AO followed by principal-eigenvector rank-one extraction.
% Notation retained: Nt/Nr BS ULA sizes; N=Nx*Ny RIS elements; J users; I Eves.
% radius_E/phi_E specify ESTIMATED Eve centers relative to the BS, not truth.
% An optional cfg.estimatedPhiRange=[phi_RE_hat, d_RE_hat] overrides them.
%
% Design choices agreed for this version:
%   * Minimize nominal sum(CRB_phi/angleScale^2 + CRB_tau/delayScale^2).
%   * OFDM for sensing (Nsc,Nsym); ONE flat-fading channel for secrecy.
%   * Same V,W,Phi hardware design used in the respective operating phases.
%   * Eve SINR constraints at discrete angle-range ellipse points.
%   * Ellipses are FIXED during AO, including feasibility restoration.
%   * Noise-only sensing likelihood; no residual SI/clutter model here.
%
% FIM order: [phi(1:I),tau(1:I),Re(eta(1:I)),Im(eta(1:I))].
% The complex echo gain is alpha_l*eta_l, evaluated at eta_l=1. eta is an
% UNKNOWN nuisance parameter. alpha_l contains the nominal four-leg loss/RCS.
% The FIM includes BOTH RIS passages, ALL subcarriers and cross-target terms.
% FIM is averaged over known random transmit waveforms, with R=sum(V,3)+W;
% its inverse is NOT the Monte Carlo mean of conditional inverse FIMs.
%
% cfg.localizationCov: 2-by-2-by-I covariance proxy in [phi(rad),tau(s)] order.
% Supply estimator covariance, or the matching blocks of initial full CRB.
% If empty, a clearly labeled REFERENCE CRB from isotropic covariance and the
% initial RIS is used. This is NOT a simulated initial localization result.
% A CRB-based ellipse assumes approximately efficient, unbiased estimation;
% it is not a guaranteed error bound. Mahalanobis radius 3 has ~98.89% joint
% coverage in TWO Gaussian dimensions (not the 99.73% one-dimensional rule).
%
% Requirements: CVX and Manopt on MATLAB path. cfg.checkOnly=true needs neither.
% Main local helpers: derivative_matrices, fim_value_gradient, solve_covariance,
% constraint_values, make_ellipses. No determinant surrogate or inverse jitter.
% Corrected v3: feasible AO with a nested RIS-only augmented Lagrangian.
% 1. Hold V,W fixed. Manopt/AL proposes a unitary RIS using relative SINR
%    residuals: 1-SINR_user/threshold and SINR_eve/threshold-1.
% 2. Retain that RIS only if ORIGINAL sampled constraints pass and CRLB does
%    not increase. Otherwise this block remains unchanged; rejection is logged.
% 3. At the retained RIS, CVX minimizes CRLB with EXPLICIT sampled SINR,
%    PSD, power and FIM-floor constraints. There is NO covariance AL penalty.
% 4. Validate the actual SINRs and CRLB before retaining the covariance update.
% This replaces the previous joint-AL algorithm; it is not a tuning-only edit.
%
% cfg.Miter: maximum full AO iterations; cfg.maxInnerIter: maximum RIS AL
% iterations at FIXED covariances; cfg.manoptMaxIter: RCG steps per AL call.
% There is no objective-flatness convergence test. Only a joint numerical KKT
% test with the SAME multipliers for both blocks can certify the relaxed AO.
% In v4 this flag is saved as run.relaxedConverged, not a recovery certificate.
% KKT multipliers come from the exact covariance SDP; a small RIS AL gradient
% alone does not establish joint stationarity. Finite budgets can end without
% a KKT certificate. Feasible monotone AO does not by itself prove KKT limits.
% In exact arithmetic, the acceptance rule gives nonincreasing, bounded-below
% accepted objective values, hence objective-value convergence. This is NOT a
% theorem of convergence to a local minimum or to a KKT point.
%
% Initialization remains feasibility-only unless initializationObjective='crlb'.
% The geometry, FIM, uncertainty samples, power/noise and thresholds are unchanged.
% Covariance SDP rows use fixed positive scales: channel bounds at initialization,
% actual reference interference-plus-noise powers during AO. Duals are converted
% back to one fixed constraint convention for the joint KKT test.
% RIS AL instead uses actual relative SINR violations, so zero user SINR gives
% violation 1, regardless of channel magnitude. Thresholds are NOT relaxed.
%
% v4 final evaluation uses V_j = lambda_max,j*u_max,j*u_max,j' only.
% W and Phi_RIS stay at the terminal accepted v3 values. No residual covariance
% is moved into W, and no rescaling or additional optimization is performed.
% Main outputs (V,W,FIM,CRLB,secrecy,power,feasibility) refer to this extraction.
% Raw CVX covariances remain in run.relaxedDesign for eigenvalue inspection.
% run.history/innerHistory describe the RELAXED AO before extraction, not a
% rank-one optimization trajectory. run.relaxedConverged/relaxedKKT concern
% that relaxed endpoint only. No KKT claim is made for the extracted design:
% run.converged=false and run.terminalKKT/run.recoveredKKT are empty.
% A failed recovery validation is reported; no fallback replaces its metrics.
% Existing inputs/output metric field names remain compatible with the runner.
% Change the runner function call from _v3 to _v4. Keep separate result files
% when comparing versions. Label the AO plot as relaxed AO (before extraction).

if nargin<23 || isempty(cfg), cfg=struct; end
cfg=configuration(cfg,var_noise_user);
validateattributes(Nsim,{'numeric'},{'scalar','integer','positive'});
validateattributes(Nt,{'numeric'},{'scalar','integer','positive'});
validateattributes(Nr,{'numeric'},{'scalar','integer','positive'});
validateattributes(N,{'numeric'},{'scalar','integer','positive'});
validateattributes(Nx,{'numeric'},{'scalar','integer','positive'});
validateattributes(J,{'numeric'},{'scalar','integer','positive'});
validateattributes(I,{'numeric'},{'scalar','integer','positive'});
assert(mod(N,Nx)==0,'N must equal Nx*Ny, with integer Ny.');
assert(all([Delta,lambda_,radius_R,Pmax,var_noise_user,var_noise_eve]>0));
assert(isscalar(Krice) && isreal(Krice) && Krice>=0);
RCS=expand_vector(RCS,I,'RCS'); assert(all(RCS>0));
gu=expand_vector(snr_th_dl_user,J,'user SINR');
ge=expand_vector(snr_th_dl_eve,I,'Eve SINR');
assert(all(gu>0) && all(ge>0),'SINR thresholds must be positive LINEAR values.');
if ~cfg.checkOnly
    assert(exist('cvx_begin','file')==2,'Install CVX and run cvx_setup first.');
    assert(exist('unitaryfactory','file')==2 && exist('conjugategradient','file')==2, ...
        'Add Manopt to the MATLAB path.');
end
savedRng=rng; cleanup=onCleanup(@()rng(savedRng)); %#ok<NASGU>
out=struct('cfg',cfg,'angleCRLB',nan(I,Nsim),'delayCRLB',nan(I,Nsim), ...
    'objective',nan(1,Nsim),'secrecyRate',nan(1,Nsim), ...
    'power',nan(1,Nsim),'feasibleSampled',false(1,Nsim));
out.sim=cell(1,Nsim);
for ii=1:Nsim
    rng(cfg.seed+ii-1,'twister');
    m=build_model(Nt,Nr,N,Nx,J,I,Delta,lambda_,Krice,RCS, ...
        column_value(radius_U,J,ii),column_value(radius_E,I,ii),radius_R, ...
        column_value(phi_U,J,ii),column_value(phi_E,I,ii),phi_R, ...
        gu,ge,var_noise_user,var_noise_eve,Pmax,cfg);
    % Phi=initial_ris(m);
    % R0=eye(Nt)/Nt;

    [Phi,w0]=initial_ris(m);
R0=w0*w0';


    % Diagonal congruence scaling; never mix seconds and radians numerically.
    m.parameterScale=[cfg.angleScale*ones(I,1);cfg.delayScale*ones(I,1);ones(2*I,1)];
    [F0,~]=fim_value_gradient(Phi,R0,m,false);
    assert(all(diag(F0)>0),'Zero FIM derivative at the reference design.');
    m.parameterScale=m.parameterScale./sqrt(diag(F0));
    [F0,~]=fim_value_gradient(Phi,R0,m,false);
    [C0,ok]=inverse_information(F0,cfg.rcondTol);
    assert(ok,['Reference FIM is unidentifiable/ill-conditioned. Check target ', ...
        'separation, sensing bandwidth, array geometry and initial RIS.']);
    units=[cfg.angleScale*ones(I,1);cfg.delayScale*ones(I,1)];
    m.A=zeros(4*I,2*I);
    m.A(1:2*I,:)=diag(m.parameterScale(1:2*I)./units);
    m.objectiveScale=real(trace(m.A'*C0*m.A));
    m.A=m.A/sqrt(m.objectiveScale); % reporting reverses this scalar scaling
    cov0=(m.parameterScale*m.parameterScale.').*C0;
    if isempty(cfg.localizationCov)
        covLoc=zeros(2,2,I);
        for ll=1:I, covLoc(:,:,ll)=cov0([ll,I+ll],[ll,I+ll]); end
        covarianceSource='reference-design CRB proxy (not measured localization errors)';
    else
        covLoc=cfg.localizationCov;
        assert(size(covLoc,1)==2 && size(covLoc,2)==2 && size(covLoc,3)==I, ...
            'localizationCov must be 2-by-2-by-I in [phi,tau] units.');
        covarianceSource='supplied localization covariance/CRB proxy';
    end
    covLoc=cfg.covarianceInflation*covLoc;
    [points,ellipses]=make_ellipses(m,covLoc,cfg.ellipseAngles,cfg.ellipseRings);
    m=attach_eve_points(m,points);
    if cfg.verbose
        fprintf('\nSimulation %d: %d users, %d Eves, %d secrecy points/Eve.\n', ...
            ii,J,I,size(points{1},1));
        fprintf('Ellipse source: %s; kept fixed during AO.\n',covarianceSource);
        fprintf('Fixed communication constraint scales: min %.3e, max %.3e.\n', ...
            min(m.constraintScale),max(m.constraintScale));
    end
    if cfg.checkOnly
        out.sim{ii}=check_derivatives(Phi,m);
        out.sim{ii}.ellipses=ellipses;
        continue;
    end
    % Find a feasible starting design. By default this solves feasibility,
    % NOT the CRLB objective. Phase-I slack is never accepted as a feasible
    % initial design. Restoration alternates covariance and RIS updates.
    initialized=false; restorationHistory=[]; restorationSweeps=0;
    if cfg.verbose
        fprintf('Initialization objective: %s; first RIS attempt is structured.\n', ...
            cfg.initializationObjective);
    end
    for attempt=1:cfg.initializationTrials
        if attempt>1, [Phi,~]=qr(randn(N)+1i*randn(N)); end
        [candidate,~]=solve_covariance(Phi,m,false);
        if candidate.ok, initialized=true; break; end
        for rr=1:cfg.restoreMaxIter
            restorationSweeps=restorationSweeps+1;
            [rest,~]=solve_covariance(Phi,m,true);
            if ~rest.ok, break; end
            restorationHistory(end+1)=max(max(rest.g),0); %#ok<AGROW>
            problem.M=unitaryfactory(N,1);
            problem.cost=@(P)restoration_cost(P,rest.V,rest.W,m);
            problem.egrad=@(P)restoration_gradient(P,rest.V,rest.W,m);
            options=manopt_options(cfg);
            [Ptry,~,~]=conjugategradient(problem,Phi,options);
            if restoration_cost(Ptry,rest.V,rest.W,m)<=restoration_cost(Phi,rest.V,rest.W,m)
                Phi=Ptry;
            end
            [candidate,~]=solve_covariance(Phi,m,false);
            if candidate.ok, initialized=true; break; end
        end
        if initialized, break; end
    end
    initialization=struct('objectiveMode',cfg.initializationObjective, ...
        'attempt',attempt,'randomFallbackUsed',attempt>1, ...
        'restorationSweeps',restorationSweeps);
    if ~initialized
        out.sim{ii}=struct('status','No feasible initial point found', ...
            'restorationHistory',restorationHistory,'initialization',initialization, ...
            'ellipses',{ellipses});
        warning('CRLB:Initialization','Simulation %d: no verified feasible point; no CRLB reported.',ii);
        continue;
    end
    current=candidate;
    initialization.normalizedCRLB=current.f*m.objectiveScale;
    if cfg.verbose
        fprintf('Initial feasible design: attempt %d; restoration sweeps %d; CRLB %.7g.\n', ...
            attempt,restorationSweeps,initialization.normalizedCRLB);
        fprintf('AO: RIS-only relative-SINR AL; covariance SDP has explicit SINR constraints.\n');
    end
    lambda=zeros(numel(current.g),1); Gamma=zeros(4*I);
    selectedLambda=lambda; selectedGamma=Gamma;
    terminalKKT=kkt_diagnostics(Phi,current.V,current.W,m,lambda,Gamma);
    [~,~,su,se]=constraint_values(Phi,current.V,current.W,m,false);
    hist=struct('objective',current.f*m.objectiveScale, ...
        'bestObjective',current.f*m.objectiveScale,'maxViolation',max(current.g), ...
        'feasible',current.ok,'accepted',true,'covarianceUpdated',false, ...
        'risAccepted',false,'sinrViolation',current.sinrViolation, ...
        'secrecyRate',secrecy_value(su,se),'rho',cfg.rho0, ...
        'cvxStatus',{{current.cvxStatus}},'message',{{'Feasible initialization'}}, ...
        'manoptInfo',{{[]}},'risStatus',{{'Not run'}},'innerSweeps',0,'innerTolerance',NaN, ...
        'innerStationarity',NaN,'stationarityRIS',terminalKKT.stationarityRIS, ...
        'stationarityCovariance',terminalKKT.stationarityCovariance, ...
        'primalResidual',terminalKKT.primal, ...
        'complementarityResidual',terminalKKT.complementarity, ...
        'kktSatisfied',false,'multiplierUpdated',false, ...
        'fimMinEigenvalue',terminalKKT.fimMinEigenvalue);
    innerHist=cell(1,cfg.Miter); bestIteration=0;
    status='AO budget reached; feasible terminal iterate, no joint KKT certificate';
    converged=false;
    for qq=1:cfg.Miter
        startObjective=current.f;
        % A RIS proposal is not an accepted AO iterate until it passes BOTH
        % physical feasibility and the original-CRLB nonincrease check.
        [proposal,ris]=solve_ris_subproblem(Phi,current.V,current.W,m);
        innerHist{qq}=ris.history;
        candidateRIS=validate_solution(proposal,current.V,current.W,m);
        risAccepted=candidateRIS.ok && candidateRIS.f<=current.f;
        if risAccepted
            Phi=proposal; current=candidateRIS;
            current.cvxStatus='Validated RIS update; previous covariances';
            risMessage='RIS update accepted';
        elseif ~candidateRIS.ok
            risMessage=['RIS proposal rejected: ',candidateRIS.failureReason];
        else
            risMessage='RIS proposal rejected: CRLB increased';
        end
        % Old covariances are a feasible witness at the retained Phi.
        % This subproblem imposes original SINR constraints explicitly.
        [trial,trialStatus]=solve_covariance(Phi,m,false,true,current);
        covarianceUpdated=trial.ok && trial.f<=current.f;
        solverFailed=~trial.ok;
        if covarianceUpdated
            current=trial;
            if trial.dualValid
                selectedLambda=trial.lambda; selectedGamma=trial.Gamma;
            else
                selectedLambda=zeros(size(selectedLambda)); selectedGamma=zeros(size(selectedGamma));
            end
            covMessage='Exact constrained covariance update accepted';
        elseif solverFailed
            covMessage=['Constrained covariance solve/validation failed: ',trial.failureReason];
        else
            covMessage='Covariance proposal rejected: recomputed CRLB increased';
        end
        % Test the two stationarity blocks at ONE matrix triple using ONE
        % set of SDP multipliers. Do not combine incompatible block multipliers.
        terminalKKT=kkt_diagnostics(Phi,current.V,current.W,m,selectedLambda,selectedGamma);
        converged=covarianceUpdated && trial.dualValid && terminalKKT.satisfied;
        message=[risMessage,'; ',covMessage];
        if converged
            status='Numerical joint KKT tolerances met for the relaxed sampled problem';
        elseif solverFailed
            status=['AO stopped: ',covMessage,'; no convergence claim'];
        end
        [~,~,su,se]=constraint_values(Phi,current.V,current.W,m,false);
        hist.objective(end+1)=current.f*m.objectiveScale;
        hist.bestObjective(end+1)=hist.objective(end); % accepted sequence is monotone
        hist.maxViolation(end+1)=max(current.g); hist.feasible(end+1)=current.ok;
        hist.accepted(end+1)=risAccepted || covarianceUpdated;
        hist.risAccepted(end+1)=risAccepted;
        hist.covarianceUpdated(end+1)=covarianceUpdated;
        hist.sinrViolation(end+1)=current.sinrViolation;
        hist.secrecyRate(end+1)=secrecy_value(su,se);
        hist.rho(end+1)=ris.rho; hist.cvxStatus{end+1}=trialStatus;
        hist.message{end+1}=message; hist.manoptInfo{end+1}=ris.manoptInfo;
        hist.risStatus{end+1}=ris.status;
        hist.innerSweeps(end+1)=ris.iterations;
        hist.innerTolerance(end+1)=ris.tolerance;
        hist.innerStationarity(end+1)=ris.stationarity;
        hist.stationarityRIS(end+1)=terminalKKT.stationarityRIS;
        hist.stationarityCovariance(end+1)=terminalKKT.stationarityCovariance;
        hist.primalResidual(end+1)=terminalKKT.primal;
        hist.complementarityResidual(end+1)=terminalKKT.complementarity;
        hist.kktSatisfied(end+1)=converged;
        hist.multiplierUpdated(end+1)=ris.multiplierUpdated;
        hist.fimMinEigenvalue(end+1)=terminalKKT.fimMinEigenvalue;
        if current.f<startObjective, bestIteration=qq; end
        if cfg.verbose
            fprintf('AO %d: CRLB %.7g; secrecy %.7g; actual SINR violation %.2e; feasible %d.\n', ...
                qq,current.f*m.objectiveScale,hist.secrecyRate(end),current.sinrViolation,current.ok);
            fprintf('%s\n',message);
        end
        if converged || solverFailed, break; end
    end
    innerHist=innerHist(1:qq);
    selectedIteration=numel(hist.objective)-1;
    selectedInnerIteration=ris.iterations;
    if converged
        returnedPoint='terminal accepted iterate meeting numerical joint KKT tolerances';
    else
        returnedPoint='terminal accepted iterate; feasible, convergence not certified';
    end
    relaxedKKT=kkt_diagnostics(Phi,current.V,current.W,m,selectedLambda,selectedGamma);
    relaxedDesign=struct('Phi_RIS',Phi,'V',Pmax*current.V,'W',Pmax*current.W);
    if cfg.verbose
        fprintf('%s\nRelaxed AO endpoint: %s (outer %d, inner %d).\n', ...
            status,returnedPoint,selectedIteration,selectedInnerIteration);
    end
    % User-requested principal-eigenvector extraction; keep W and Phi fixed.
    relaxedStatus=status; relaxedConverged=converged;
    [Vr,beam,lambdaMax]=recover_rank_one(current.V);
    final=validate_solution(Phi,Vr,current.W,m);
    rankOneRecovered=all(lambdaMax>0);
    if ~rankOneRecovered
        if isempty(final.failureReason)
            final.failureReason='At least one extracted user covariance is zero (rank zero).';
        else
            final.failureReason=[final.failureReason, ...
                ' At least one extracted user covariance is zero (rank zero).'];
        end
        final.ok=false;
    end
    % Never reuse the raw CVX inverse/objective after changing V.
    [~,~,F]=fim_objective(Phi,sum(final.V,3)+final.W,m,false);
    [invF,crlbValid]=inverse_information(F,cfg.rcondTol);
    C=nan(4*I);
    if crlbValid
        C=(m.parameterScale*m.parameterScale.').*invF;
    else
        warning('CRLB:RankOneFIM', ...
            'Extracted FIM failed inversion/conditioning checks; CRLB is NaN.');
    end
    converged=false; terminalKKT=[];
    returnedPoint='principal-eigenvector extraction of terminal relaxed AO iterate';
    if final.ok
        status=['Rank-one extraction passed sampled validation. Relaxed AO: ',relaxedStatus];
    else
        status=['Rank-one extraction failed validation: ',final.failureReason, ...
            ' Relaxed AO: ',relaxedStatus];
        warning('CRLB:RankOneValidation','%s',final.failureReason);
    end
    [~,~,sinrU,sinrE]=constraint_values(Phi,final.V,final.W,m,false);
    sr=secrecy_value(sinrU,sinrE);
    [densePoints,~]=make_ellipses(m,covLoc,2*cfg.ellipseAngles,2*cfg.ellipseRings);
    denseModel=attach_eve_points(m,densePoints);
    [gdense,~,~,~,denseSINRViolation]=constraint_values(Phi,final.V,final.W,denseModel,false);
    denseOK=all(isfinite(gdense)) && denseSINRViolation<=cfg.feasTol;
    if ~denseOK
        warning('CRLB:GridValidation',['Denser validation grid has a violation. ', ...
            'Increase ellipseAngles/ellipseRings; no continuous-region guarantee.']);
    end
    out.angleCRLB(:,ii)=diag(C(1:I,1:I));
    out.delayCRLB(:,ii)=diag(C(I+1:2*I,I+1:2*I));
    out.objective(ii)=NaN;
    if crlbValid, out.objective(ii)=final.f*m.objectiveScale; end
    out.secrecyRate(ii)=sr;
    out.power(ii)=Pmax*real(trace(sum(final.V,3)+final.W));
    out.feasibleSampled(ii)=final.ok;
    if cfg.verbose
        fprintf('Rank-one evaluation: CRLB %.7g; secrecy %.7g; power %.7g W; sampled feasible %d.\n', ...
            out.objective(ii),sr,out.power(ii),final.ok);
    end
    out.sim{ii}=struct('status',status,'Phi_RIS',Phi, ...
        'V',Pmax*final.V,'W',Pmax*final.W,'beamformers',sqrt(Pmax)*beam, ...
        'rankOneRecovered',rankOneRecovered,'history',hist,'bestIteration',bestIteration, ...
        'historyDesign','relaxed AO before rank-one extraction', ...
        'relaxedStatus',relaxedStatus,'relaxedConverged',relaxedConverged, ...
        'recoveryMethod','principal eigenvector; W and Phi unchanged', ...
        'principalEigenvalues',Pmax*lambdaMax,'crlbValid',crlbValid, ...
        'iterationsCompleted',numel(hist.objective)-1, ...
        'innerHistory',{innerHist},'converged',converged,'returnedPoint',returnedPoint, ...
        'selectedIteration',selectedIteration,'selectedInnerIteration',selectedInnerIteration, ...
        'relaxedKKT',relaxedKKT,'terminalKKT',terminalKKT,'relaxedDesign',relaxedDesign, ...
        'multipliers',selectedLambda,'fimMultiplier',selectedGamma, ...
        'multipliersOriginal',selectedLambda./m.constraintScale, ...
        'communicationConstraintScale',m.constraintScale, ...
        'recoveredKKT',[],'algorithm','feasible AO: nested RIS AL and exact covariance SDP', ...
        'FIM_scaled',F,'parameterScale',m.parameterScale, ...
        'CRB_full',C,'CRB_angleDelay',C(1:2*I,1:2*I), ...
        'covarianceSource',covarianceSource,'localizationCov',covLoc, ...
        'ellipses',{ellipses},'evePoints',{points},'sinrUsers',sinrU, ...
        'sinrEvePoints',sinrE,'denseGridFeasible',denseOK, ...
        'denseGridMaxViolation',max(gdense),'denseGridSINRViolation',denseSINRViolation, ...
        'sinrViolation',final.sinrViolation,'geometry',m.geom, ...
        'secrecyRate',sr,'objective',out.objective(ii),'power',out.power(ii), ...
        'feasibleSampled',final.ok,'validationFailureReason',final.failureReason, ...
        'restorationHistory',restorationHistory,'initialization',initialization);
end
% No silent exclusion of failed trials from averages.
out.meanAngleCRLB=mean(out.angleCRLB,2);
out.meanDelayCRLB=mean(out.delayCRLB,2);
out.feasibilityRate=mean(out.feasibleSampled);
out.fimParameterOrder='[phi;tau;real(eta);imag(eta)]';
out.boundType='inverse of waveform-averaged conditional FIM';
end

function cfg=configuration(cfg,noise)
defaults=struct('Nsc',128,'Nsym',8,'delta_f',125e3,'var_noise_bs',noise, ...
    'angleScale',pi/180,'delayScale',1e-9,'localizationCov',[], ...
    'covarianceInflation',1,'ellipseRadius',3,'ellipseAngles',8,'ellipseRings',2, ...
    'estimatedPhiRange',[],'sideX',[],'Miter',20,'manoptMaxIter',30, ...
    'restoreMaxIter',8,'initializationTrials',2,'initializationObjective','feasibility', ...
    'rho0',10,'rhoMax',1e7,'multiplierMax',1e6, ...
    'maxInnerIter',10,'innerTol0',1e-2,'innerTolDecay',0.5,'innerTolMin',1e-6, ...
    'kktTol',1e-4,'complementarityTol',1e-4,'alDescentTol',1e-7, ...
    'penaltyGrowth',2,'penaltyProgress',0.5, ...
    'feasTol',1e-5,'psdTol',1e-7,'fimFloor',1e-7,'rcondTol',1e-12, ...
    'solver','sdpt3','seed',1,'verbose',true, ...
    'checkOnly',false,'checkManoptGradient',false,'pageBatchSize',8);
names=fieldnames(defaults);
for jj=1:numel(names)
    if ~isfield(cfg,names{jj}), cfg.(names{jj})=defaults.(names{jj}); end
end
validateattributes(cfg.pageBatchSize,{'numeric'},{'scalar','integer','positive'});
validateattributes(cfg.Nsc,{'numeric'},{'scalar','integer','>=',2});
validateattributes(cfg.Nsym,{'numeric'},{'scalar','integer','positive'});
validateattributes(cfg.Miter,{'numeric'},{'scalar','integer','positive'});
validateattributes(cfg.maxInnerIter,{'numeric'},{'scalar','integer','positive'});
validateattributes(cfg.manoptMaxIter,{'numeric'},{'scalar','integer','positive'});
validateattributes(cfg.initializationTrials,{'numeric'},{'scalar','integer','positive'});
validateattributes(cfg.restoreMaxIter,{'numeric'},{'scalar','integer','nonnegative'});
assert(ischar(cfg.initializationObjective) || ...
    (isstring(cfg.initializationObjective) && isscalar(cfg.initializationObjective)), ...
    'initializationObjective must be feasibility or crlb.');
cfg.initializationObjective=lower(char(cfg.initializationObjective));
assert(any(strcmp(cfg.initializationObjective,{'feasibility','crlb'})), ...
    'initializationObjective must be feasibility or crlb.');
assert(cfg.innerTol0>=cfg.innerTolMin && cfg.innerTolMin>0 && ...
    cfg.innerTolMin<=cfg.kktTol && cfg.innerTolDecay>0 && cfg.innerTolDecay<1);
assert(cfg.rho0>0 && cfg.rhoMax>=cfg.rho0 && cfg.multiplierMax>0 && ...
    cfg.penaltyGrowth>1 && cfg.penaltyProgress>0 && cfg.penaltyProgress<1);
assert(cfg.kktTol>0 && cfg.complementarityTol>0 && cfg.alDescentTol>=0);
validateattributes(cfg.ellipseAngles,{'numeric'},{'scalar','integer','>=',4});
validateattributes(cfg.ellipseRings,{'numeric'},{'scalar','integer','positive'});
assert(all([cfg.delta_f,cfg.var_noise_bs,cfg.angleScale,cfg.delayScale, ...
    cfg.covarianceInflation,cfg.ellipseRadius,cfg.fimFloor]>0));
end

function m=build_model(Nt,Nr,N,Nx,J,I,d,lambda,Krice,RCS,ru,re,rR, ...
    pu,pe,pR,gu,ge,nu,ne,Pmax,cfg)
m=struct('Nt',Nt,'Nr',Nr,'N',N,'I',I,'J',J,'cfg',cfg,'Pmax',Pmax, ...
    'gu',gu,'ge',ge,'noiseU',nu,'noiseE',ne,'c',3e8,'lambda',lambda, ...
    'RCS',RCS,'Delta',d,'A',[],'parameterScale',ones(4*I,1));
m.freq=m.c/lambda+(0:cfg.Nsc-1)*cfg.delta_f;
ris=[-sin(pR)*rR,cos(pR)*rR,0];
tx=[((0:Nt-1)'-(Nt-1)/2)*d,zeros(Nt,2)];
rx=[((0:Nr-1)'-(Nr-1)/2)*d,zeros(Nr,2)];
Ny=N/Nx; [iy,iz]=ndgrid((0:Ny-1)-(Ny-1)/2,(0:Nx-1)-(Nx-1)/2);
offset=[zeros(N,1),d*iy(:),d*iz(:)]; risXYZ=ris+offset;
m.geom=struct('txXYZ',tx,'rxXYZ',rx,'risXYZ',risXYZ,'risCenter',ris, ...
    'dTxRIS',rR,'dRISRx',rR,'centerPathLength',2*rR,'offset',offset);
m.sideX=cfg.sideX;
if isempty(m.sideX), m.sideX=sign(-ris(1)); end
assert(ismember(m.sideX,[-1,1]),'Set cfg.sideX to +1 or -1 for RIS broadside.');
uXY=[-sin(pu).*ru,cos(pu).*ru]; eXY=[-sin(pe).*re,cos(pe).*re];
dxu=uXY(:,1)-ris(1); dyu=uXY(:,2)-ris(2);
dxe=eXY(:,1)-ris(1); dye=eXY(:,2)-ris(2);
m.userRange=hypot(dxu,dyu); m.userPhi=atan2(-dyu,m.sideX*dxu);
m.range=hypot(dxe,dye); m.phi=atan2(-dye,m.sideX*dxe);
if ~isempty(cfg.estimatedPhiRange)
    assert(isequal(size(cfg.estimatedPhiRange),[I,2]));
    m.phi=cfg.estimatedPhiRange(:,1); m.range=cfg.estimatedPhiRange(:,2);
end
assert(all(abs(m.userPhi)<pi/2) && all(abs(m.phi)<pi/2), ...
    'Users and estimated Eves must be on the selected reflecting side.');
assert(all(m.range>0) && all(m.userRange>0));
DB=distances(risXYZ,tx); DR=distances(rx,risXYZ);
m.h_BR=(rR./DB).*exp(-1i*2*pi/m.c*(DB-rR).*reshape(m.freq,1,1,[]));
m.h_RB=(rR./DR).*exp(-1i*2*pi/m.c*(DR-rR).*reshape(m.freq,1,1,[]));
if isfinite(Krice)
    % Same phenomenological diffuse component across tones, as in previous
    % near-field code. Not a geometric multipath/delay model.
    m.h_BR=sqrt(Krice/(1+Krice))*m.h_BR+sqrt(1/(1+Krice))*(randn(N,Nt)+1i*randn(N,Nt))/sqrt(2);
    m.h_RB=sqrt(Krice/(1+Krice))*m.h_RB+sqrt(1/(1+Krice))*(randn(Nr,N)+1i*randn(Nr,N))/sqrt(2);
end
m.userRows=zeros(J,N);
for jj=1:J
    a=spherical_response(m.userPhi(jj),m.userRange(jj),m.freq(1),m);
    m.userRows(jj,:)=sqrt(Pmax*comm_loss(m.userRange(jj),m)/nu)*a.';
end
m.alpha=sqrt(echo_loss(m.range,m));
% Precompute parameter-dependent RIS operators, but retain both unknown Phi
% factors: Q_i[n] = h_RB[n]*Phi*T_i[n]*Phi*h_BR[n].
m.T=complex(zeros(N,N,4*I,cfg.Nsc));
for nn=1:cfg.Nsc
    omega=2*pi*(nn-1)*cfg.delta_f;
    for ll=1:I
        [a,ap,at]=spherical_response(m.phi(ll),m.range(ll),m.freq(nn),m);
        tau=(m.geom.centerPathLength+2*m.range(ll))/m.c;
        gain=sqrt(2*cfg.Nsym*Pmax/cfg.var_noise_bs)*m.alpha(ll)*exp(-1i*omega*tau);
        aa=a*a.';
        m.T(:,:,ll,nn)=gain*(ap*a.'+a*ap.');
        m.T(:,:,I+ll,nn)=gain*(at*a.'+a*at.'-1i*omega*aa);
        m.T(:,:,2*I+ll,nn)=gain*aa;
        m.T(:,:,3*I+ll,nn)=1i*gain*aa;
    end
end
end

function [a,ap,at]=spherical_response(phi,r,f,m)
u=[m.sideX*cos(phi);-sin(phi);0]; up=[-m.sideX*sin(phi);-cos(phi);0];
v=r*u.'-m.geom.offset; D=sqrt(sum(v.^2,2));
a=(r./D).*exp(-1i*2*pi*f/m.c*(D-r));
if nargout>1
    Dp=(v*(r*up))./D; Dr=(v*u)./D;
    ap=a.*(-Dp./D-1i*2*pi*f/m.c*Dp);
    at=(m.c/2)*a.*(1/r-Dr./D-1i*2*pi*f/m.c*(Dr-1));
end
end

function pl=comm_loss(r,m)
% Preserve original center-distance loss and element-area normalization.
Gt=10^2.5; Gr=10^1.2; Aiso=m.lambda^2/(4*pi);
br=(m.lambda/(4*pi*m.geom.dTxRIS))^2;
rr=(m.lambda./(4*pi*r)).^2;
pl=Gt*Gr*br.*rr*m.Delta^4/Aiso^2;
end

function pl=echo_loss(r,m)
Gt=10^2.5; Gr=Gt; Aiso=m.lambda^2/(4*pi);
br=(m.lambda/(4*pi*m.geom.dTxRIS))^2;
rb=(m.lambda/(4*pi*m.geom.dRISRx))^2;
rr=(m.lambda./(4*pi*r)).^2;
pl=Gt*br.*rr*m.Delta^4/Aiso^3.*m.RCS.*rb.*rr*m.Delta^4/Aiso^2*Gr;
end

function [P,w0]=initial_ris(m)
% [~,~,V]=svd(m.h_BR(:,:,1),'econ'); x=m.h_BR(:,:,1)*V(:,1); x=x/norm(x);

[~,~,V]=svd(m.h_BR(:,:,1),'econ');
w0=V(:,1);
w0=w0/norm(w0);

x=m.h_BR(:,:,1)*w0;
x=x/norm(x);

y=zeros(m.N,1);
for ll=1:m.I
    a=spherical_response(m.phi(ll),m.range(ll),m.freq(1),m);
    y=y+conj(a)/norm(a);
end
y=y/norm(y); p=(y+conj(x))/2; q=(y-conj(x))/(2i);
B=complex(zeros(m.N,0)); pq=[p,q];
[~,order]=sort(sum(abs(pq).^2,1),'descend');
for z=pq(:,order)
    for pass=1:2, z=z-B*(B'*z); end
    if norm(z)>1e-12, B(:,end+1)=z/norm(z); end %#ok<AGROW>
end
[Q,~]=qr(B); U=[B,Q(:,size(B,2)+1:end)]; P=U*U.';
end

function [points,ellipses]=make_ellipses(m,C,nAngles,nRings)
points=cell(m.I,1); ellipses=cell(m.I,1);
for ll=1:m.I
    % tau=(d_BR+d_RB+2r)/c: convert full covariance, not just its diagonal.
    A=diag([1,m.c/2]); Cr=A*real(C(:,:,ll))*A'; Cr=(Cr+Cr')/2;
    [U,D]=eig(Cr); d=real(diag(D));
    assert(all(isfinite(Cr(:))) && min(d)>=-1e-10*max(max(d),eps), ...
        'Invalid localization covariance.');
    L=U*diag(sqrt(max(d,0)));
    offsets=zeros(2,1);
    for ring=1:nRings
        t=2*pi*(0:nAngles-1)/nAngles;
        offsets=[offsets,m.cfg.ellipseRadius*(ring/nRings)*L*[cos(t);sin(t)]]; %#ok<AGROW>
    end
    center=[m.phi(ll);m.range(ll)]; pts=(center+offsets).';
    if any(pts(:,2)<=0) || any(abs(pts(:,1))>=pi/2)
        error('CRLB:EllipseOutsideSector', ...
            ['Eve %d uncertainty samples leave the physical sector r>0 m, |phi|<90 deg.\n', ...
             'Center: r=%.6g m, phi=%.6g deg. Sampled ranges: [%.6g, %.6g] m; ', ...
             'sampled angles: [%.6g, %.6g] deg. Pmax=%.6g W (%.6g dBW).\n', ...
             'This is NOT a test for overlap between Eves. With localizationCov=[], ', ...
             'lower Pmax enlarges the reference-CRB ellipse. If localization was ', ...
             'performed in a separate phase, supply its covariance through ', ...
             'cfg.localizationCov. No uncertainty samples were clipped or shrunk.'], ...
            ll,center(2),center(1)*180/pi,min(pts(:,2)),max(pts(:,2)), ...
            min(pts(:,1))*180/pi,max(pts(:,1))*180/pi,m.Pmax,10*log10(m.Pmax));
    end
    points{ll}=pts;
    ellipses{ll}=struct('centerPhiRange',center,'covPhiRange',Cr, ...
        'mahalanobisRadius',m.cfg.ellipseRadius, ...
        'marginalHalfWidths',m.cfg.ellipseRadius*sqrt(diag(Cr)), ...
        'xyPoints',m.geom.risCenter(1:2)+[m.sideX*pts(:,2).*cos(pts(:,1)),-pts(:,2).*sin(pts(:,1))]);
end
end

function m=attach_eve_points(m,points)
count=sum(cellfun(@(p)size(p,1),points)); m.eveRows=complex(zeros(count,m.N));
m.eveThreshold=zeros(count,1); m.eveTarget=zeros(count,1); pos=0;
for ll=1:m.I
    for pp=1:size(points{ll},1)
        pos=pos+1; phi=points{ll}(pp,1); r=points{ll}(pp,2);
        a=spherical_response(phi,r,m.freq(1),m);
        m.eveRows(pos,:)=sqrt(m.Pmax*comm_loss(r,m)/m.noiseE)*a.';
        m.eveThreshold(pos)=m.ge(ll); m.eveTarget(pos)=ll;
    end
end
% Fixed, RIS-independent upper bounds on the magnitudes of the affine
% covariance coefficients, valid for unitary P:
% ||row*P*B||^2 <= ||row||^2 * ||B||_2^2.
% Own-stream coefficient is H/gamma, other-stream/AN coefficients are +/-H.
% Thus dividing by max(1,1/gamma)*this bound keeps each coefficient O(1).
% Compute once per fixed set of uncertainty points, NEVER per RIS iteration.
brPower=norm(m.h_BR(:,:,1),2)^2;
m.userConstraintScale=max(1,brPower*sum(abs(m.userRows).^2,2).*max(1,1./m.gu));
m.eveConstraintScale=max(1,brPower*sum(abs(m.eveRows).^2,2).*max(1,1./m.eveThreshold));
m.constraintScale=[m.userConstraintScale; ...
    reshape(repmat(m.eveConstraintScale.',m.J,1),[],1)];
assert(all(isfinite(m.constraintScale)) && all(m.constraintScale>=1), ...
    'Communication constraint scales must be finite and positive.');
end

function D=derivative_matrices(P,m)
if ~page_math_available()
    D=derivative_matrices_reference(P,m); return;
end
d=4*m.I; D=complex(zeros(m.Nr,m.Nt,d,m.cfg.Nsc));
scale=reshape(m.parameterScale,1,1,d,1);
for first=1:m.cfg.pageBatchSize:m.cfg.Nsc
    ids=first:min(first+m.cfg.pageBatchSize-1,m.cfg.Nsc); nb=numel(ids);
    L=reshape(pagemtimes(m.h_RB(:,:,ids),P),m.Nr,m.N,1,nb);
    B=reshape(pagemtimes(P,m.h_BR(:,:,ids)),m.N,m.Nt,1,nb);
    D(:,:,:,ids)=pagemtimes(pagemtimes(L,m.T(:,:,:,ids)),B).*scale;
end
end

function [F,K,D]=fim_value_gradient(P,R,m,needMap)
if ~page_math_available()
    [F,K,D]=fim_value_gradient_reference(P,R,m,needMap); return;
end
D=derivative_matrices(P,m); d=4*m.I; K=[];
if needMap
    % Stack receive/subcarrier samples; columns are (Tx index, parameter).
    A=reshape(permute(D,[1 4 2 3]),m.Nr*m.cfg.Nsc,m.Nt*d);
    H=reshape(A'*A,m.Nt,d,m.Nt,d);
    % Row (a,b) is vec((sum_n D_a[n]'*D_b[n]).^T)^T.
    K=reshape(permute(H,[3 1 2 4]),m.Nt*m.Nt,d*d).';
    F=real(reshape(K*R(:),d,d));
else
    % No covariance map needed inside RCG: form the small d-by-d Gram matrix.
    A=reshape(permute(D,[1 2 4 3]),m.Nr*m.Nt*m.cfg.Nsc,d);
    DR=pagemtimes(D,R);
    B=reshape(permute(DR,[1 2 4 3]),m.Nr*m.Nt*m.cfg.Nsc,d);
    F=real(A'*B);
end
F=(F+F.')/2;
end

function [f,G,F]=fim_objective(P,R,m,needGradient)
[F,~,D]=fim_value_gradient(P,R,m,false);
[C,ok]=inverse_information(F,m.cfg.rcondTol);
G=zeros(m.N);
if ~ok, f=Inf; return; end
Z=C*m.A; f=real(trace(m.A'*Z));
if ~needGradient, return; end
G=fim_ris_pullback(P,R,m,D,-Z*Z.');
end

function [C,ok]=inverse_information(F,tol)
C=[]; ok=false;
if any(~isfinite(F(:))), return; end
F=(F+F.')/2; [L,flag]=chol(F,'lower');
ok=flag==0 && rcond(F)>tol;
if ok, C=L'\(L\eye(size(F))); C=(C+C.')/2; end
end

function [g,G,su,se,sinrViolation,rawg]=constraint_values(P,V,W,m,needGradient,weights)
% g and its weighted gradient use fixed scaled constraints. su,se remain
% actual SINRs. sinrViolation checks relative threshold errors independently
% of the fixed scaling; rawg is retained for diagnostics only.
if nargin<6, weights=[]; end
if needGradient, weights=weights./m.constraintScale; end
R=sum(V,3)+W; B=m.h_BR(:,:,1);
hu=m.userRows*P*B; he=m.eveRows*P*B;
ne=size(he,1); g=zeros(m.J+ne*m.J,1); G=zeros(m.N);
su=zeros(m.J,1); se=zeros(ne,m.J); validDenominators=true;
for jj=1:m.J
    D=(1+1/m.gu(jj))*V(:,:,jj)-R;
    g(jj)=1-real(hu(jj,:)*D*hu(jj,:)');
    desired=real(hu(jj,:)*V(:,:,jj)*hu(jj,:)');
    denominator=1+real(hu(jj,:)*(R-V(:,:,jj))*hu(jj,:)');
    validDenominators=validDenominators && isfinite(denominator) && denominator>0;
    su(jj)=desired/denominator;
    if needGradient
        G=G-2*weights(jj)*m.userRows(jj,:)'*(hu(jj,:)*D*B');
    end
end
for pp=1:ne
    for jj=1:m.J
        idx=m.J+(pp-1)*m.J+jj;
        D=(1+1/m.eveThreshold(pp))*V(:,:,jj)-R;
        g(idx)=real(he(pp,:)*D*he(pp,:)')-1;
        denominator=1+real(he(pp,:)*(R-V(:,:,jj))*he(pp,:)');
        validDenominators=validDenominators && isfinite(denominator) && denominator>0;
        se(pp,jj)=real(he(pp,:)*V(:,:,jj)*he(pp,:)')/denominator;
        if needGradient, G=G+2*weights(idx)*m.eveRows(pp,:)'*(he(pp,:)*D*B'); end
    end
end
rawg=g; g=rawg./m.constraintScale;
% Relative violations: user SINR >= gu; Eve SINR <= ge. Do not replace
% these checks by g_scaled<=feasTol: large scales can hide SINR violations.
eveViolation=bsxfun(@rdivide,se,m.eveThreshold)-1;
sinrViolation=max([0;1-su./m.gu;eveViolation(:);-se(:)]);
if ~validDenominators || any(~isfinite(su)) || any(~isfinite(se(:)))
    sinrViolation=Inf;
end
end

function [g,G]=relative_sinr_constraints(P,V,W,m,weights)
% Exact relative SINR residuals at fixed covariances; no channel-norm divisor.
% These are smooth while interference+noise is positive. They are used by
% Manopt only; the covariance SDP keeps equivalent AFFINE constraints.
if nargin<6, weights=[]; end
needGradient=nargout>1;
B=m.h_BR(:,:,1); hu=m.userRows*P*B; he=m.eveRows*P*B;
ne=size(he,1); nc=m.J+ne*m.J; g=zeros(nc,1); G=zeros(m.N);
if needGradient && isempty(weights), weights=ones(nc,1); end
for jj=1:m.J
    others=W;
    for ll=1:m.J, if ll~=jj, others=others+V(:,:,ll); end; end
    h=hu(jj,:); a=real(h*V(:,:,jj)*h'); b=1+real(h*others*h');
    if ~isfinite(b) || b<=0, g(:)=Inf; return; end
    g(jj)=1-a/(m.gu(jj)*b);
    if needGradient
        D=-V(:,:,jj)/(m.gu(jj)*b)+(a/(m.gu(jj)*b^2))*others;
        G=G+2*weights(jj)*m.userRows(jj,:)'*(h*D*B');
    end
    for pp=1:ne
        idx=m.J+(pp-1)*m.J+jj; h=he(pp,:);
        a=real(h*V(:,:,jj)*h'); b=1+real(h*others*h');
        if ~isfinite(b) || b<=0, g(:)=Inf; return; end
        g(idx)=a/(m.eveThreshold(pp)*b)-1;
        if needGradient
            D=V(:,:,jj)/(m.eveThreshold(pp)*b)-(a/(m.eveThreshold(pp)*b^2))*others;
            G=G+2*weights(idx)*m.eveRows(pp,:)'*(h*D*B');
        end
    end
end
end

function [value,GP,le,Ge,F]=ris_al_value(P,V,W,m,lambda,Gamma,rho)
data=ris_al_data(P,V,W,m,lambda,Gamma,rho);
value=data.value; le=data.le; Ge=data.Ge; F=data.F; GP=zeros(m.N);
if nargout>1, GP=ris_al_data_gradient(P,V,W,m,data); end
end

function data=ris_al_data(P,V,W,m,lambda,Gamma,rho)
R=sum(V,3)+W;
[F,~,D]=fim_value_gradient(P,R,m,false);
[C,ok]=inverse_information(F,m.cfg.rcondTol);
g=relative_sinr_constraints(P,V,W,m);
data=struct('value',Inf,'le',lambda,'Ge',Gamma,'F',F,'D',D, ...
    'R',R,'Z',[],'ok',ok && all(isfinite(g)));
if ~data.ok, return; end
le=max(0,lambda+rho*g);
Ge=positive_part(Gamma+rho*(m.cfg.fimFloor*eye(size(F))-F));
Z=C*m.A;
data.value=real(trace(m.A'*Z))+(sum(le.^2)+sum(Ge(:).^2))/(2*rho);
data.le=le; data.Ge=Ge; data.Z=Z;
end

function GP=ris_al_data_gradient(P,V,W,m,data)
GP=zeros(m.N);
if ~data.ok, return; end
GP=fim_ris_pullback(P,data.R,m,data.D,-data.Z*data.Z.'-data.Ge);
[~,Gc]=relative_sinr_constraints(P,V,W,m,data.le); GP=GP+Gc;
end

function [costfun,gradfun,evalfun]=make_ris_callbacks(V,W,m,lambda,Gamma,rho)
% One cached point only. Recreated after EVERY AL parameter update and AO call.
% Cost-only line searches do not calculate unused gradients.
cachedP=[]; data=[]; cachedG=[]; hasGradient=false;
costfun=@cost; gradfun=@grad; evalfun=@evaluate;
    function ensure(P)
        if isempty(data) || ~isequal(P,cachedP)
            data=ris_al_data(P,V,W,m,lambda,Gamma,rho);
            cachedP=P; cachedG=[]; hasGradient=false;
        end
    end
    function value=cost(P)
        ensure(P); value=data.value;
    end
    function G=grad(P)
        ensure(P);
        if ~hasGradient
            cachedG=ris_al_data_gradient(P,V,W,m,data); hasGradient=true;
        end
        G=cachedG;
    end
    function [value,G,le,Ge,F]=evaluate(P)
        G=grad(P); value=data.value; le=data.le; Ge=data.Ge; F=data.F;
    end
end

function GP=ris_al_gradient(P,V,W,m,lambda,Gamma,rho)
[~,GP]=ris_al_value(P,V,W,m,lambda,Gamma,rho);
end

function [P,info]=solve_ris_subproblem(P,V,W,m)
% Hold V,W fixed for ALL multiplier/penalty updates below. No covariance
% update occurs inside this loop. The caller validates its terminal proposal.
nc=m.J+size(m.eveRows,1)*m.J; d=4*m.I;
lambda=zeros(nc,1); Gamma=zeros(d); rho=m.cfg.rho0;
previousProgress=Inf; updates=0; stationarity=Inf; risInfo=[];
h=struct('iteration',{},'objective',{},'secrecyRate',{},'sinrViolation',{}, ...
    'feasible',{},'rho',{},'stationarity',{},'tolerance',{},'multiplierUpdated',{});
status='RIS AL budget reached'; tolerance=m.cfg.innerTol0;
for rr=1:m.cfg.maxInnerIter
    tolerance=max(m.cfg.innerTolMin,m.cfg.innerTol0*m.cfg.innerTolDecay^updates);
    problem.M=unitaryfactory(m.N,1);
    [problem.cost,problem.egrad,cachedEvaluate]=make_ris_callbacks(V,W,m,lambda,Gamma,rho);
    options=manopt_options(m.cfg); options.tolgradnorm=max(1e-10,0.25*tolerance);
    if m.cfg.checkManoptGradient && rr==1, checkgradient(problem); end
    before=problem.cost(P);
    [trial,~,risInfo]=conjugategradient(problem,P,options);
    if any(~isfinite(trial(:))) || ...
            norm(trial'*trial-eye(m.N),'fro')>m.cfg.feasTol*sqrt(m.N)
        status='RIS solver returned a nonfinite or nonunitary proposal'; break;
    end
    after=problem.cost(trial);
    if ~isfinite(after) || after>before+m.cfg.alDescentTol*max(1,abs(before))
        status='RIS AL domain/descent check failed'; break;
    end
    P=trial;
    [~,G,le,Ge,F]=cachedEvaluate(P);
    tangent=G-P*((P'*G+G'*P)/2); stationarity=norm(tangent,'fro');
    g=relative_sinr_constraints(P,V,W,m);
    point=validate_solution(P,V,W,m);
    [~,~,su,se]=constraint_values(P,V,W,m,false);
    complementarity=max(norm(le.*g,Inf), ...
        abs(trace(Ge*(m.cfg.fimFloor*eye(d)-F))));
    met=stationarity<=tolerance;
    h(end+1)=struct('iteration',rr,'objective',point.f*m.objectiveScale, ...
        'secrecyRate',secrecy_value(su,se),'sinrViolation',point.sinrViolation, ...
        'feasible',point.ok,'rho',rho,'stationarity',stationarity, ...
        'tolerance',tolerance,'multiplierUpdated',false); %#ok<AGROW>
    if m.cfg.verbose
        fprintf('  RIS AL %d: violation %.2e; gradient %.2e; rho %.2e.\n', ...
            rr,point.sinrViolation,stationarity,rho);
    end
    if point.ok && stationarity<=m.cfg.kktTol && complementarity<=m.cfg.complementarityTol
        status='Fixed-covariance RIS KKT tolerances met'; break;
    end
    % If RCG has not met the requested inner accuracy, continue solving the
    % SAME AL subproblem. Do not update multipliers on an inaccurate solve.
    if ~met, continue; end
    progress=max(norm(max(g,-lambda/rho),Inf), ...
        norm((m.cfg.fimFloor*eye(d)-F)- ...
        negative_part(m.cfg.fimFloor*eye(d)-F+Gamma/rho),'fro'));
    lambda=min(m.cfg.multiplierMax,le);
    Gamma=positive_part(Ge,m.cfg.multiplierMax);
    h(end).multiplierUpdated=true; updates=updates+1;
    if updates>1 && progress>m.cfg.penaltyProgress*previousProgress
        if rho*m.cfg.penaltyGrowth>m.cfg.rhoMax
            status='RIS penalty cap reached without convergence'; break;
        end
        rho=rho*m.cfg.penaltyGrowth;
    end
    previousProgress=progress;
end
info=struct('status',status,'iterations',rr,'rho',rho,'stationarity',stationarity, ...
    'tolerance',tolerance,'multiplierUpdated',updates>0, ...
    'manoptInfo',risInfo,'history',h);
end

function GP=fim_ris_pullback(P,R,m,D,S)
if ~page_math_available()
    GP=fim_ris_pullback_reference(P,R,m,D,S); return;
end
% Batch parameters at ONE subcarrier to bound N-by-N gradient storage.
d=4*m.I; GP=complex(zeros(m.N));
for nn=1:m.cfg.Nsc
    RB=m.h_RB(:,:,nn); BR=m.h_BR(:,:,nn);
    left=RB*P; right=P*BR;
    mixed=2*reshape(D(:,:,:,nn),m.Nr*m.Nt,d)*S;
    Gd=pagemtimes(reshape(mixed,m.Nr,m.Nt,d),R);
    T=m.T(:,:,:,nn).*reshape(m.parameterScale,1,1,d);
    TR=pagemtimes(T,right); LT=pagemtimes(left,T);
    term1=pagemtimes(pagemtimes(RB',Gd),'none',TR,'ctranspose');
    term2=pagemtimes(pagemtimes(LT,'ctranspose',Gd,'none'),BR');
    GP=GP+sum(term1+term2,3);
end
end

function [GV,GW]=covariance_lagrangian_gradient(P,m,map,S,weights)
% Real differential convention: df=Re tr(G^H dV).
% Input weights multiply g_scaled; convert once to weights for raw channels.
weights=weights./m.constraintScale;
G0=reshape(map'*S(:),m.Nt,m.Nt); G0=(G0+G0')/2;
hu=m.userRows*P*m.h_BR(:,:,1); he=m.eveRows*P*m.h_BR(:,:,1);
Hu=zeros(m.Nt,m.Nt,m.J); He=zeros(m.Nt,m.Nt,size(he,1));
for jj=1:m.J
    Hu(:,:,jj)=hu(jj,:)'*hu(jj,:);
    G0=G0+weights(jj)*Hu(:,:,jj);
end
for pp=1:size(he,1)
    He(:,:,pp)=he(pp,:)'*he(pp,:);
    ids=m.J+(pp-1)*m.J+(1:m.J);
    G0=G0-sum(weights(ids))*He(:,:,pp);
end
GW=(G0+G0')/2; GV=repmat(GW,1,1,m.J);
for jj=1:m.J
    GV(:,:,jj)=GV(:,:,jj)-(1+1/m.gu(jj))*weights(jj)*Hu(:,:,jj);
    for pp=1:size(he,1)
        idx=m.J+(pp-1)*m.J+jj;
        GV(:,:,jj)=GV(:,:,jj)+(1+1/m.eveThreshold(pp))*weights(idx)*He(:,:,pp);
    end
    GV(:,:,jj)=(GV(:,:,jj)+GV(:,:,jj)')/2;
end
end

function res=stationarity_residual(P,V,W,GP,GV,GW)
% RIS tangent projection and unit-step covariance projected-gradient mapping.
% The covariance projection includes ALL PSD blocks and their SHARED trace cap.
% Evaluate both at the SAME point, not at different intermediate block updates.
res=struct('ris',Inf,'covariance',Inf);
if any(~isfinite(GP(:))) || any(~isfinite(GV(:))) || any(~isfinite(GW(:)))
    return;
end
T=P'*GP; tangent=GP-P*((T+T')/2);
[PV,PW]=project_covariances(V-GV,W-GW);
res=struct('ris',norm(tangent,'fro'), ...
    'covariance',sqrt(sum(abs(V(:)-PV(:)).^2)+norm(W-PW,'fro')^2));
end

function [PV,PW]=project_covariances(V,W)
% Euclidean projection onto V_j>=0, W>=0, sum_j trace(V_j)+trace(W)<=1.
Nt=size(W,1); J=size(V,3); U=cell(J+1,1); vals=zeros(Nt,J+1);
for jj=1:J+1
    if jj<=J, X=V(:,:,jj); else, X=W; end
    [U{jj},D]=eig((X+X')/2); vals(:,jj)=real(diag(D));
end
v=vals(:); positive=max(v,0);
if sum(positive)>1
    sorted=sort(v,'descend'); shifts=(cumsum(sorted)-1)./(1:numel(v)).';
    active=find(sorted>shifts,1,'last'); threshold=shifts(active);
    positive=max(v-threshold,0);
end
vals=reshape(positive,Nt,J+1); PV=zeros(size(V)); PW=zeros(size(W));
for jj=1:J+1
    X=U{jj}*diag(vals(:,jj))*U{jj}'; X=(X+X')/2;
    if jj<=J, PV(:,:,jj)=X; else, PW=X; end
end
end

function X=positive_part(A,cap)
A=real((A+A.')/2); [U,D]=eig(A); d=max(real(diag(D)),0);
if nargin>1, d=min(d,cap); end
X=U*diag(d)*U.'; X=(X+X.')/2;
end
function X=negative_part(A)
X=-positive_part(-A);
end

function kkt=kkt_diagnostics(P,V,W,m,lambda,Gamma,res)
% For the relaxed, SAMPLED problem in normalized covariance/parameter units.
% Includes primal/dual feasibility, complementarity, both stationarity blocks.
% A small projected-gradient mapping is a numerical first-order diagnostic,
% not a local-minimum/global-optimum or continuous-region certificate.
R=sum(V,3)+W; [g,~,~,~,sinrViolation,rawg]=constraint_values(P,V,W,m,false);
if nargin<7
    [F,map,D]=fim_value_gradient(P,R,m,true);
    [C,ok]=inverse_information(F,m.cfg.rcondTol);
    res=struct('ris',Inf,'covariance',Inf,'F',F);
    if ok
        Z=C*m.A; S=-(Z*Z.')-Gamma;
        GP=fim_ris_pullback(P,R,m,D,S);
        [~,Gc]=constraint_values(P,V,W,m,true,lambda); GP=GP+Gc;
        [GV,GW]=covariance_lagrangian_gradient(P,m,map,S,lambda);
        res=stationarity_residual(P,V,W,GP,GV,GW); res.F=F;
    end
end
F=res.F; minF=min(eig((F+F.')/2));
psdViolation=max(0,-min(real(eig((W+W')/2))));
for jj=1:m.J
    psdViolation=max(psdViolation,-min(real(eig((V(:,:,jj)+V(:,:,jj)')/2))));
end
unitary=norm(P'*P-eye(m.N),'fro')/max(1,sqrt(m.N));
primal=max([0;g;real(trace(R))-1;psdViolation;unitary;m.cfg.fimFloor-minF]);
complementarity=max(norm(lambda.*g,Inf), ...
    abs(trace(Gamma*(m.cfg.fimFloor*eye(size(F))-F))));
dualViolation=max([0;-lambda;-min(eig((Gamma+Gamma.')/2))]);
kkt=struct('primal',primal,'dual',dualViolation, ...
    'stationarityRIS',res.ris,'stationarityCovariance',res.covariance, ...
    'stationarity',max(res.ris,res.covariance),'complementarity',complementarity, ...
    'fimMinEigenvalue',minF,'sinrViolation',sinrViolation, ...
    'rawConstraintViolation',max([0;rawg]),'satisfied',false);
kkt.satisfied=all(isfinite([primal,dualViolation,res.ris,res.covariance,complementarity,sinrViolation])) ...
    && primal<=m.cfg.feasTol && dualViolation<=m.cfg.feasTol ...
    && sinrViolation<=m.cfg.feasTol ...
    && psdViolation<=m.cfg.psdTol && minF>=0.9*m.cfg.fimFloor ...
    && kkt.stationarity<=m.cfg.kktTol && complementarity<=m.cfg.complementarityTol;
end

function [f,G]=restoration_cost(P,V,W,m)
g=constraint_values(P,V,W,m,false); t=max(g,0); f=0.5*sum(t.^2);
if nargout>1, [~,G]=constraint_values(P,V,W,m,true,t); end
end
function G=restoration_gradient(P,V,W,m)
[~,G]=restoration_cost(P,V,W,m);
end

function [sol,status]=solve_covariance(P,m,phaseOne,optimizeCRLB,reference)
% Exact constrained covariance SDP for initialization, restoration and AO.
% Initialization can omit the CRLB objective; AO always minimizes CRLB.
% The same original SINR, PSD, power and FIM-floor constraints are retained.
Nt=m.Nt; J=m.J; d=4*m.I; na=2*m.I;
if nargin<4, optimizeCRLB=false; end
minimizeCRLB=optimizeCRLB || strcmp(m.cfg.initializationObjective,'crlb');
hu=m.userRows*P*m.h_BR(:,:,1); he=m.eveRows*P*m.h_BR(:,:,1);
nu=size(hu,1); ne=size(he,1); nc=nu+ne*J;
% For an AO update use denominators at the CURRENT feasible reference.
% They are fixed NUMBERS throughout CVX, so the original constraints stay
% affine/equivalent. Initialization keeps its existing channel-based scaling.
localScale=m.constraintScale;
if nargin>=5
    for jj=1:J
        others=reference.W;
        for ll=1:J, if ll~=jj, others=others+reference.V(:,:,ll); end; end
        localScale(jj)=1+real(hu(jj,:)*others*hu(jj,:)');
        for pp=1:ne
            idx=J+(pp-1)*J+jj;
            localScale(idx)=1+real(he(pp,:)*others*he(pp,:)');
        end
    end
    assert(all(isfinite(localScale)) && all(localScale>0), ...
        'Covariance reference must have positive interference-plus-noise powers.');
end
Hu=complex(zeros(Nt,Nt,nu)); He=complex(zeros(Nt,Nt,ne));
for jj=1:nu, Hu(:,:,jj)=(hu(jj,:)'*hu(jj,:))/localScale(jj); end
for pp=1:ne, He(:,:,pp)=he(pp,:)'*he(pp,:); end
if ~phaseOne, [~,map]=fim_value_gradient(P,eye(Nt)/Nt,m,true); end
sol=struct('ok',false,'f',Inf,'failureReason','CVX did not return a valid solution'); status='Not run';
cvx_begin quiet
    if ~isempty(m.cfg.solver), cvx_solver(m.cfg.solver); end
    cvx_precision high
    dual variable lambdaCVX
    dual variable gammaCVX
    expression gc(nc)
    variable Vc(Nt,Nt,J) hermitian semidefinite
    variable Wc(Nt,Nt) hermitian semidefinite
    expression Rc(Nt,Nt)
    Rc=sum(Vc,3)+Wc;
    if phaseOne
        variable slack(nc) nonnegative
        minimize(sum(slack))
    else
        expression F(d,d)
        F=real(reshape(map*reshape(Rc,Nt*Nt,1),d,d));
        if minimizeCRLB
            variable T(na,na) symmetric
            minimize(trace(T))
        else
            minimize(0)
        end
    end
    for jj=1:J
        gc(jj)=1/localScale(jj)-real(trace(Hu(:,:,jj)*((1+1/m.gu(jj))*Vc(:,:,jj)-Rc)));
    end
    for pp=1:ne
        for jj=1:J
            idx=J+(pp-1)*J+jj;
            gc(idx)=real(trace((He(:,:,pp)/localScale(idx))*((1+1/m.eveThreshold(pp))*Vc(:,:,jj)-Rc)))-1/localScale(idx);
        end
    end
    subject to
        real(trace(Rc))<=1;
        if phaseOne
            gc<=slack;
        else
            lambdaCVX : gc <= 0;
gammaCVX : (F-m.cfg.fimFloor*eye(d)) == semidefinite(d);
            if minimizeCRLB
                [F,m.A;m.A.',T]==semidefinite(d+na);
            end
        end
cvx_end
status=cvx_status;
if ~any(strcmp(status,{'Solved','Inaccurate/Solved'}))
    sol.failureReason=['CVX status: ',status];
    return;
end
if any(~isfinite(Vc(:))) || any(~isfinite(Wc(:)))
    sol.failureReason='CVX returned nonfinite covariances';
    return;
end
Vn=double(Vc); Wn=double(Wc); Wn=(Wn+Wn')/2;
for jj=1:J, Vn(:,:,jj)=(Vn(:,:,jj)+Vn(:,:,jj)')/2; end
if phaseOne
    sol=struct('V',Vn,'W',Wn,'ok',psd_power_valid(Vn,Wn,m), ...
        'g',constraint_values(P,Vn,Wn,m,false),'cvxStatus',status);
else
    sol=validate_solution(P,Vn,Wn,m); sol.cvxStatus=status;
    % Convert SDP duals to the FIXED g_raw/m.constraintScale convention used
    % by the joint KKT check. The physical constraints have not changed.
    sol.lambda=double(lambdaCVX).*m.constraintScale./localScale;
    sol.Gamma=double(gammaCVX); sol.covarianceConstraintScale=localScale;
    sol.dualValid=all(isfinite(sol.lambda(:))) && all(isfinite(sol.Gamma(:)));
end
end

function sol=validate_solution(P,V,W,m)
[g,~,su,se,sinrViolation,rawg]=constraint_values(P,V,W,m,false);
[f,~,F]=fim_objective(P,sum(V,3)+W,m,false);
reason='';
if ~psd_power_valid(V,W,m)
    reason='PSD or power validation failed';
elseif any(~isfinite(g)) || ~isfinite(sinrViolation) || sinrViolation>m.cfg.feasTol
    [userRatio,jbad]=min(su./m.gu);
    ratio=bsxfun(@rdivide,se,m.eveThreshold); [eveRatio,idx]=max(ratio(:));
    [pbad,stream]=ind2sub(size(ratio),idx);
    reason=sprintf(['Actual SINRs failed: user %d SINR %.6g / minimum %.6g ', ...
        '(ratio %.3g); worst Eve point %d stream %d SINR %.6g / maximum %.6g ', ...
        '(ratio %.3g); relative violation %.3g.'], ...
        jbad,su(jbad),m.gu(jbad),userRatio,pbad,stream,se(pbad,stream), ...
        m.eveThreshold(pbad),eveRatio,sinrViolation);
elseif ~isfinite(f)
    reason='FIM inversion/conditioning check failed';
elseif min(eig((F+F.')/2))<0.9*m.cfg.fimFloor
    reason='Scaled FIM eigenvalue floor failed validation';
end
sol=struct('V',V,'W',W,'g',g,'rawg',rawg,'sinrViolation',sinrViolation, ...
    'f',f,'ok',isempty(reason),'failureReason',reason);
end
function ok=psd_power_valid(V,W,m)
ok=real(trace(sum(V,3)+W))<=1+m.cfg.feasTol ...
    && min(real(eig((W+W')/2)))>=-m.cfg.psdTol;
for jj=1:m.J
    ok=ok && min(real(eig((V(:,:,jj)+V(:,:,jj)')/2)))>=-m.cfg.psdTol;
end
end

function [Vr,beam,lambdaMax]=recover_rank_one(V)
% Principal eigenpair of each RAW CVX covariance. Covariances here use the
% same normalized-power units as the AO; physical outputs are scaled by Pmax.
% Symmetrization removes only floating-point Hermitian asymmetry.
Nt=size(V,1); J=size(V,3);
Vr=complex(zeros(size(V))); beam=complex(zeros(Nt,J)); lambdaMax=zeros(J,1);
for jj=1:J
    H=(V(:,:,jj)+V(:,:,jj)')/2;
    [U,L]=eig(H);
    [largest,idx]=max(real(diag(L)));
    % A feasible nonzero PSD matrix has largest>0. Zero yields a zero beam,
    % which is explicitly flagged and validated by the caller, not hidden.
    lambdaMax(jj)=max(largest,0);
    beam(:,jj)=sqrt(lambdaMax(jj))*U(:,idx);
    Vr(:,:,jj)=beam(:,jj)*beam(:,jj)';
end
end

function sr=secrecy_value(sinrU,sinrE)
% Same worst-user/worst-sampled-Eve secrecy metric as before; no matrix changes.
% A nonphysical/nonfinite SINR cannot be reported as a valid secrecy rate.
if any(~isfinite(sinrU(:))) || any(~isfinite(sinrE(:))) || ...
        any(sinrU(:)<0) || any(sinrE(:)<0)
    sr=NaN; return;
end
perUser=log2(1+sinrU(:))-log2(1+max(sinrE,[],1).');
sr=max(0,min(perUser));
end

function checks=check_derivatives(P,m)
R=eye(m.Nt)/m.Nt; [f,G]=fim_objective(P,R,m,true);
Z=randn(m.N)+1i*randn(m.N); Z=Z/norm(Z,'fro'); h=1e-6;
fp=fim_objective(P+h*Z,R,m,false); fm=fim_objective(P-h*Z,R,m,false);
fd=(fp-fm)/(2*h); an=real(trace(G'*Z));
err=abs(fd-an)/max([abs(fd),abs(an),1e-8]);
[F,K]=fim_value_gradient(P,R,m,true);
% A complex, nondiagonal covariance catches transpose/conjugation mistakes
% that an isotropic reference covariance cannot detect.
Ctest=randn(m.Nt)+1i*randn(m.Nt); Rtest=Ctest*Ctest'; Rtest=Rtest/trace(Rtest);
[Ftest,~]=fim_value_gradient(P,Rtest,m,false);
mapError=norm(Ftest-real(reshape(K*Rtest(:),4*m.I,4*m.I)),'fro')/max(norm(Ftest,'fro'),eps);
V=repmat(R/(2*m.J),1,1,m.J); W=R/2;
g=constraint_values(P,V,W,m,false); weights=randn(size(g));
[~,Gc]=constraint_values(P,V,W,m,true,weights);
gp=constraint_values(P+h*Z,V,W,m,false); gm=constraint_values(P-h*Z,V,W,m,false);
fdc=weights.'*(gp-gm)/(2*h); anc=real(trace(Gc'*Z));
errc=abs(fdc-anc)/max([abs(fdc),abs(anc),1e-8]);
checks=struct('objective',f,'crlbGradientRelativeError',err, ...
    'constraintGradientRelativeError',errc,'fimMapRelativeError',mapError);
% Relative-SINR RIS AL, including an active matrix-floor penalty.
[gr,Gr]=relative_sinr_constraints(P,V,W,m,weights);
gp=relative_sinr_constraints(P+h*Z,V,W,m);
gm=relative_sinr_constraints(P-h*Z,V,W,m);
fd=weights.'*(gp-gm)/(2*h); an=real(trace(Gr'*Z));
errr=abs(fd-an)/max([abs(fd),abs(an),1e-8]);
rho=m.cfg.rho0; lambda=max(0,-rho*gr)+0.5; Gamma=rho*(F+eye(size(F)));
[~,Ga]=ris_al_value(P,V,W,m,lambda,Gamma,rho);
fp=ris_al_value(P+h*Z,V,W,m,lambda,Gamma,rho);
fm=ris_al_value(P-h*Z,V,W,m,lambda,Gamma,rho);
fd=(fp-fm)/(2*h); an=real(trace(Ga'*Z));
erra=abs(fd-an)/max([abs(fd),abs(an),1e-8]);
checks.relativeSINRGradientRelativeError=errr;
checks.alRISGradientRelativeError=erra;
checks.fastMath=check_fast_equivalence(P,m,V,W,lambda,Gamma,rho);
disp(checks);
assert(err<2e-3 && errc<2e-4 && mapError<1e-10,'Derivative/map check failed.');
assert(errr<2e-3 && erra<2e-3,'Relative-SINR/RIS AL derivative check failed.');
end
function options=manopt_options(cfg)
options=struct('verbosity',0,'maxiter',cfg.manoptMaxIter,'tolgradnorm',1e-6);
end
function D=distances(A,B)
D=sqrt((A(:,1)-B(:,1).').^2+(A(:,2)-B(:,2).').^2+(A(:,3)-B(:,3).').^2);
assert(all(D(:)>0),'Propagation endpoints cannot coincide.');
end
function x=expand_vector(x,n,name)
if isscalar(x), x=repmat(x,n,1); end
x=x(:); assert(numel(x)==n && all(isfinite(x)),[name,' has wrong size/nonfinite values.']);
end
function x=column_value(x,n,ii)
if isscalar(x), x=repmat(x,n,1);
elseif size(x,1)==n && size(x,2)>1, x=x(:,min(ii,size(x,2)));
else, x=x(:);
end
assert(numel(x)==n && all(isfinite(x)),'Geometry input has wrong size/nonfinite values.');
end

function yes=page_math_available()
persistent available
if isempty(available)
    available=exist('pagemtimes','builtin')==5 || exist('pagemtimes','file')==2;
end
yes=available;
end

function checks=check_fast_equivalence(P,m,V,W,lambda,Gamma,rho)
C=randn(m.Nt)+1i*randn(m.Nt); R=C*C'; R=R/trace(R);
[F,K,D]=fim_value_gradient(P,R,m,true);
[Fr,Kr,Dr]=fim_value_gradient_reference(P,R,m,true);
Fm=fim_value_gradient(P,R,m,false);
S=randn(4*m.I); S=(S+S.')/2;
G=fim_ris_pullback(P,R,m,D,S);
Gr=fim_ris_pullback_reference(P,R,m,Dr,S);
checks=struct('derivatives',norm(D(:)-Dr(:))/max(norm(Dr(:)),eps), ...
    'FIM',norm(F-Fr,'fro')/max(norm(Fr,'fro'),eps), ...
    'FIMwithoutMap',norm(Fm-Fr,'fro')/max(norm(Fr,'fro'),eps), ...
    'covarianceMap',norm(K-Kr,'fro')/max(norm(Kr,'fro'),eps), ...
    'pullback',norm(G-Gr,'fro')/max(norm(Gr,'fro'),eps));
[cost,grad,evaluate]=make_ris_callbacks(V,W,m,lambda,Gamma,rho);
f=cost(P); G=grad(P); [fr,Gr]=ris_al_value(P,V,W,m,lambda,Gamma,rho);
checks.cachedCost=abs(f-fr)/max(1,abs(fr));
checks.cachedGradient=norm(G-Gr,'fro')/max(1,norm(Gr,'fro'));
% Change the point, then revisit the old point to detect stale cache contents.
Q=P+1e-5*(randn(size(P))+1i*randn(size(P)));
grad(Q); [fc,Gc]=evaluate(P);
checks.cacheRevisit=max(abs(fc-fr)/max(1,abs(fr)),norm(Gc-Gr,'fro')/max(1,norm(Gr,'fro')));
assert(all(structfun(@(x)isfinite(x) && x<1e-9,checks)), ...
    'Fast/reference kernel or cache equivalence check failed.');
end

function D=derivative_matrices_reference(P,m)
d=4*m.I; D=complex(zeros(m.Nr,m.Nt,d,m.cfg.Nsc));
for nn=1:m.cfg.Nsc
    L=m.h_RB(:,:,nn)*P; B=P*m.h_BR(:,:,nn);
    for aa=1:d
        D(:,:,aa,nn)=m.parameterScale(aa)*(L*m.T(:,:,aa,nn)*B);
    end
end
end

function [F,K,D]=fim_value_gradient_reference(P,R,m,needMap)
D=derivative_matrices_reference(P,m); d=4*m.I; F=zeros(d); K=[];
if needMap, K=complex(zeros(d*d,m.Nt*m.Nt)); end
for aa=1:d
    for bb=aa:d
        M=zeros(m.Nt);
        for nn=1:m.cfg.Nsc, M=M+D(:,:,aa,nn)'*D(:,:,bb,nn); end
        F(aa,bb)=real(trace(M*R)); F(bb,aa)=F(aa,bb);
        if needMap
            row=reshape(M.',1,[]); % trace(M*R)=vec(M^T)^T vec(R)
            K(aa+(bb-1)*d,:)=row;
            if bb~=aa
                K(bb+(aa-1)*d,:)=reshape(conj(M),1,[]); % M_ji=M_ij^H
            end
        end
    end
end
end

function GP=fim_ris_pullback_reference(P,R,m,D,S)
% Gradient of <S,F>, with S real symmetric; BOTH RIS passages differentiated.
d=4*m.I; GP=zeros(m.N);
for nn=1:m.cfg.Nsc
    RB=m.h_RB(:,:,nn); BR=m.h_BR(:,:,nn);
    left=RB*P; right=P*BR;
    mixed=2*reshape(D(:,:,:,nn),m.Nr*m.Nt,d)*S;
    for aa=1:d
        Gd=reshape(mixed(:,aa),m.Nr,m.Nt)*R;
        T=m.parameterScale(aa)*m.T(:,:,aa,nn);
        GP=GP+RB'*Gd*(T*right)'+(left*T)'*Gd*BR';
    end
end
end
