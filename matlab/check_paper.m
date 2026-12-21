% Independent check of the paper's main numbers in MATLAB.
% The Julia code solves the problem by backward induction. Here the values come from a
% linear program instead: V is the smallest function with V >= R and V_t >= -c + P*V_{t+1}.
% Needs the Optimization Toolbox.
% Run with:  matlab -batch "run('matlab/check_paper.m')"

P = [0.50 0.40 0.10 0.00 0.00
     0.20 0.45 0.30 0.05 0.00
     0.05 0.25 0.45 0.20 0.05
     0.00 0.10 0.30 0.45 0.15
     0.00 0.05 0.15 0.35 0.45];
R = 20*(1:5)';  c = 2;  T = 12;  M = 5;

% Unknowns: V_0, ..., V_T stacked in one column. The next line encodes P*V_{t+1} - V_t <= c.
A = [zeros(T*M, M) kron(eye(T), P)] - [eye(T*M) zeros(T*M, M)];
lower = repmat(R, T + 1, 1);
upper = [inf(T*M, 1); R];                       % forced sale at time T
[v, ~, flag] = linprog(ones((T + 1)*M, 1), A, c*ones(T*M, 1), [], [], lower, upper, ...
    optimoptions('linprog', 'Display', 'none', 'OptimalityTolerance', 1e-10));
assert(flag == 1)
V = reshape(v, M, T + 1);

sells = V - R < 1e-6;                           % sell where the value equals the sale price
[~, first] = max(sells);
cutoffs = first - 1;                            % states are numbered from 0 in the paper

% Two-digit rounding, as printed in the paper.
assert(isequal(round(V(:, 1)', 2), [53.35 57.25 64.68 80 100]))
assert(round(mean(V(:, 1)), 2) == 71.06)
assert(isequal(cutoffs(1:T), [3 3 3 3 3 3 3 3 2 2 2 2]))

[W, D] = eig(P');
[~, k] = min(abs(diag(D) - 1));
stationary = (W(:, k)/sum(W(:, k)))';
assert(isequal(round(stationary, 4), [.1445 .2849 .3051 .1869 .0787]))
assert(isequal(round(sort(eig(P), 'descend')', 4), [1 .6795 .3595 .1801 .0808]))

fprintf('Time-0 values: %s\nMean value: %.2f\nCutoffs: %s\nAll checks pass.\n', ...
    num2str(V(:, 1)', '%.2f  '), mean(V(:, 1)), num2str(cutoffs(1:T)))
