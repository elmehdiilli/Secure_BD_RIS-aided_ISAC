% Faster CPU implementation of the attached v4; same model and solver budgets.
% Requires ONLY the accompanying function plus installed CVX and Manopt.
% Preserve the supplied user-SINR sweep and RIS-size settings.
% Geometry is spherical-wave; BS arrays are ULAs, RIS is a UPA.
% Nominal angle-delay CRLB objective; discrete robust Eve SINR constraints.
clear; clc; close all;

Nsim=1; Nt=16; Nr=16; J=2; I=2;
c=3e8; fc=6e9; lambda_=c/fc; Delta=lambda_/2;
Krice=10^(15/10); RCS=1e-3;
radius_U=linspace(30,30,J).'; radius_E=linspace(19,25,I).'; radius_R=22;
if I==1, radius_E=19; end
phi_U=linspace(-15,5,J).'*pi/180;
phi_E=linspace(-30,-20,I).'*pi/180;
% For I>1, set DISTINCT estimated positions, e.g.:
% radius_E=[19;25]; phi_E=[-20;-12]*pi/180;
phi_R=-40*pi/180;
Pmax=10^(-10/10); % 20 dBW = 100 W.
snr_bob_dB=8:2:20;
snr_th_dl_user=10.^(snr_bob_dB/10);
snr_th_dl_eve=10^(5/10);
N_cases=[100 ]; Nx_cases=[10]; % N=Nx*Ny; Ny=10 in both cases.


k_b=1.38e-23; T=298; NF=10^(5/10);
B_comm=50e6;
var_noise_user=k_b*T*B_comm*NF;
var_noise_eve=var_noise_user;



cfg=struct;
cfg.Nsc=128; cfg.Nsym=8; cfg.delta_f=125e3;
% Unitary OFDM normalization: E||x[n]||^2=Pmax on each of Nsc active tones
% yields average time-domain transmit power Pmax. The FFT preserves noise
% variance, here k*T*Fs*NF with Fs=Nsc*delta_f. This is not Nsc*Pmax watts.
cfg.var_noise_bs=k_b*T*(cfg.Nsc*cfg.delta_f)*NF;
cfg.angleScale=pi/180; % 1 degree, expressed in radians
cfg.delayScale=1e-9;  % 1 ns, expressed in seconds
% Objective = sum_l CRB_phi_l/(1 degree)^2 + CRB_tau_l/(1 ns)^2.
% Change these two fixed reference accuracies to change the design tradeoff.
cfg.ellipseRadius=3;
cfg.ellipseAngles=4; cfg.ellipseRings=2; % center + 8 surrounding points per Eve
cfg.covarianceInflation=1;
cfg.localizationCov=[];
% Recommended when initial localization results are available:
% Cinit = ...; % full 2I-by-2I covariance in [phi(1:I);tau(1:I)] order
% for ll=1:I
%     cfg.localizationCov(:,:,ll)=Cinit([ll,I+ll],[ll,I+ll]);
% end
% With [] the function constructs a REFERENCE-design CRB proxy. It does not
% run the localization estimator or claim that actual error covariance=CRB.
% The proxy is frozen before AO and is independent of the swept SINR target.

cfg.Miter=20; cfg.manoptMaxIter=30; % Full AO budget; no objective-change stop.
cfg.restoreMaxIter=8; cfg.initializationTrials=2;
cfg.solver='sdpt3'; % Change to 'mosek' if installed and licensed.
cfg.seed=1; cfg.verbose=true;
cfg.checkOnly=false; % true: local gradient/map tests, WITHOUT CVX/Manopt.
cfg.pageBatchSize=8; % Subcarriers per batch; controls temporary memory only.
cfg.checkManoptGradient=false; % Enable once to use Manopt's checkgradient.

resultsFile=fullfile(fileparts(mfilename('fullpath')), ...
    ['results_vs_snr_bob_crlb_fast_',datestr(now,'yyyymmdd_HHMMSS_FFF'),'.mat']);
elapsed_s=nan(numel(N_cases),numel(snr_bob_dB));
results=cell(numel(N_cases),numel(snr_bob_dB));
crlb_angle=nan(I,numel(snr_bob_dB),numel(N_cases));
crlb_delay=nan(size(crlb_angle));
normalized_CRLB=nan(numel(N_cases),numel(snr_bob_dB));
secrecy_rate=nan(size(normalized_CRLB));
power_used=nan(size(normalized_CRLB));
% Serial loop avoids multiple competing CVX sessions and is easier to debug.
% The same seed creates matched channel realizations at every SINR threshold.

cfg.Miter = 20;        % Maximum AO iterations
cfg.maxInnerIter = 20; % Maximum RIS AL iterations per AO iteration

for nn=1:numel(N_cases)
    for ii=1:numel(snr_bob_dB)
        fprintf('\nN=%d; user SINR threshold=%g dB\n',N_cases(nn),snr_bob_dB(ii));
        runTimer=tic;
        result=sec_isac_bd_ris_optimized_manopt_unitary_crlb_v4_fast( ...
            Nsim,Nt,Nr,N_cases(nn),Nx_cases(nn),J,I,Delta,lambda_,Krice,RCS, ...
            radius_U,radius_E,radius_R,phi_U,phi_E,phi_R, ...
            snr_th_dl_user(ii),snr_th_dl_eve,var_noise_user,var_noise_eve,Pmax,cfg);
        elapsed_s(nn,ii)=toc(runTimer);
        fprintf('Elapsed: %.1f s for this SNR point.\n',elapsed_s(nn,ii));
        results{nn,ii}=result;
        if cfg.checkOnly
            fprintf('Derivative checks complete. Set cfg.checkOnly=false for optimization.\n');
            return;
        end
        crlb_angle(:,ii,nn)=result.meanAngleCRLB;
        crlb_delay(:,ii,nn)=result.meanDelayCRLB;
        normalized_CRLB(nn,ii)=mean(result.objective);
        secrecy_rate(nn,ii)=mean(result.secrecyRate);
        power_used(nn,ii)=mean(result.power);
        fprintf('Verified feasible trials: %d/%d; normalized sum CRLB=%g\n', ...
            sum(result.feasibleSampled),Nsim,normalized_CRLB(nn,ii));
        % Checkpoint after every point. Failed points remain NaN, not omitted.
        save(resultsFile,'results','crlb_angle','crlb_delay', ...
            'normalized_CRLB','secrecy_rate','power_used','snr_bob_dB', ...
            'N_cases','Nx_cases','cfg','Pmax','Nsim','Nt','Nr','J','I','elapsed_s');
    end
end

figure; hold on; grid on;
for nn=1:numel(N_cases)
    semilogy(snr_bob_dB,sum(crlb_angle(:,:,nn),1),'-o','LineWidth',1.5, ...
        'DisplayName',sprintf('N_{RIS}=%d',N_cases(nn)));
end
set(gca,'YScale','log');
xlabel('Minimum user SINR (dB)'); ylabel('Sum angle CRLB (rad^2)');
legend('Location','best'); title('Angle CRLB at estimated Eve locations');

figure; hold on; grid on;
for nn=1:numel(N_cases)
    semilogy(snr_bob_dB,sum(crlb_delay(:,:,nn),1),'-s','LineWidth',1.5, ...
        'DisplayName',sprintf('N_{RIS}=%d',N_cases(nn)));
end
set(gca,'YScale','log');
xlabel('Minimum user SINR (dB)'); ylabel('Sum delay CRLB (s^2)');
legend('Location','best'); title('Delay CRLB at estimated Eve locations');

% Accepted relaxed AO trajectory, BEFORE rank-one recovery.
% Iteration 0 is the feasible initialization.
% Average convergence over all Monte Carlo simulations.
caseIdx = 1;
thresholdIdx = 1;

runs = results{caseIdx,thresholdIdx}.sim;
nRuns = numel(runs);
histories = cell(nRuns,1);

for k = 1:nRuns
    assert(isfield(runs{k},'history') && ...
           ~isempty(runs{k}.history.objective), ...
           'Simulation %d has no convergence history. Check its status.',k);

    histories{k} = runs{k}.history.objective(:).';
    assert(all(isfinite(histories{k})), ...
           'Simulation %d contains invalid objective values.',k);
end

nPoints = max(cellfun(@numel,histories));
objectiveAll = zeros(nRuns,nPoints);

for k = 1:nRuns
    values = histories{k};
    objectiveAll(k,1:numel(values)) = values;

    % After a run stops, retain its last recorded objective.
    objectiveAll(k,numel(values)+1:end) = values(end);
end

meanObjective = mean(objectiveAll,1);

figure;
semilogy(0:nPoints-1,meanObjective,'-o','LineWidth',1.5);
grid on;
xlabel('AO iteration');
ylabel('Mean normalized sum CRLB (relaxed AO)');
title(sprintf('N_{RIS}=%d, user SINR=%g dB, %d simulations', ...
    N_cases(caseIdx),snr_bob_dB(thresholdIdx),nRuns));

%% Eigenvalues of the full CVX covariance solution (NO rank-one recovery).
% Choose one sweep point and one Monte Carlo realization; no averaging of V.
% These indices are independent of the AO convergence plot above.
%% Average eigenvalues of raw CVX covariances across simulations
eigCaseIdx = 1;
eigThresholdIdx = length(snr_th_dl_user);

eigRuns = results{eigCaseIdx,eigThresholdIdx}.sim;
nEigRuns = numel(eigRuns);

% Dimensions: eigenvalue index × user × simulation
V_eigenvalues_all = nan(Nt,J,nEigRuns);

for kk = 1:nEigRuns
    assert(isfield(eigRuns{kk},'relaxedDesign') && ...
           isfield(eigRuns{kk}.relaxedDesign,'V'), ...
           'Raw CVX covariance missing for simulation %d.',kk);

    % Raw CVX covariances, BEFORE rank-one recovery, in linear power units
    Vraw = eigRuns{kk}.relaxedDesign.V;
    assert(~isempty(Vraw) && all(isfinite(Vraw(:))), ...
           'Invalid CVX covariance in simulation %d.',kk);

    for jj = 1:J
        Vj = (Vraw(:,:,jj) + Vraw(:,:,jj)')/2;
        V_eigenvalues_all(:,jj,kk) = ...
            sort(real(eig(Vj)),'descend');
    end
end

% FIRST average in linear units, THEN convert to dB
V_eigenvalues = mean(V_eigenvalues_all,3);
V_eigenvalues_dBW = nan(Nt,J);
positive = V_eigenvalues > 0;
V_eigenvalues_dBW(positive) = ...
    10*log10(V_eigenvalues(positive));

figure('Name','Average raw CVX eigenvalues');

for jj = 1:J
    evdB = V_eigenvalues_dBW(:,jj);
    positive = V_eigenvalues(:,jj) > 0;

    if any(positive)
        peakDB = max(evdB(positive));
    else
        peakDB = 0;
    end
    floorDB = peakDB - 120; % Display floor only

    plotDB = evdB;
    plotDB(positive) = max(evdB(positive),floorDB);

    subplot(ceil(J/2),min(2,J),jj);
    bar(1:Nt,plotDB,0.8,'BaseValue',floorDB);
    hold on; grid on;

    % Nonpositive averages cannot be expressed in dB
    plot(find(~positive),floorDB*ones(sum(~positive),1), ...
         'rx','LineWidth',1.5);

    xlim([0.5,Nt+0.5]);
    ylim([floorDB-3,peakDB+3]);
    xlabel('Eigenvalue index (descending)');
    ylabel('10 log_{10}(mean eigenvalue / 1 W) (dBW)');
    title(sprintf('User %d: average over %d simulations',jj,nEigRuns));
end