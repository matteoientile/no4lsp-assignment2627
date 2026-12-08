% Compare the unified Modified Newton solver with both individual solvers
testFolder = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(testFolder), 'src'));

dimensions = [2, 10^3, 10^5];
beta_diag = [1, 1e-3, 1e-3];
for t = 1:numel(dimensions)
    verify_case(dimensions(t), true, beta_diag(t));
    verify_case(dimensions(t), false, 1e-3);
end

function verify_case(n, diagonal_problem, beta)
kmax = 100;
tolgrad = 1e-6;
bkmax = 50;
c1 = 1e-4;
rho = 0.5;
if diagonal_problem
    problem = 'Appendix A.2';
    x0 = ones(n, 1);
    f = @(x) f_diag(x, 4);
    gradf = @(x) gradf_diag(x, 4);
    Hessf = @(x) hessf_diag(x, 4);
    btmax = 50;
else
    problem = 'Problem 79';
    x0 = -ones(n, 1);
    f = @f_nondiag;
    gradf = @gradf_nondiag;
    Hessf = @hessf_nondiag;
    btmax = 35;
end

% Keep the same inputs and stopping criteria for the reference and unified runs
if diagonal_problem
    [x_ref, f_ref, gnorm_ref, k_ref, path_ref, bt_ref, q_ref, note_ref] = ...
        modnewton_backtrack_sofia(x0, f, gradf, Hessf, kmax, tolgrad, c1, rho, btmax, bkmax, beta);
else
    [x_ref, f_ref, gnorm_ref, k_ref, path_ref, bt_ref] = ...
        modnewton_backtrack_matteo(x0, f, gradf, Hessf, kmax, tolgrad, c1, rho, btmax, bkmax, beta);
    % Matteo's test computes q from the trajectory after the solver returns
    q_ref = reference_order(x0, path_ref);
end

% The reference trajectory is available at every dimension for Problem 79
% Check each accepted point as the unified solver asks for its new gradient
gradient_calls = 0;
if diagonal_problem
    test_grad = gradf;
else
    test_grad = @check_iterate;
end
[xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note] = ...
    modnewton_backtrack(x0, f, test_grad, Hessf, kmax, tolgrad, c1, rho, btmax, bkmax, beta);

label = sprintf('%s, n = %d', problem, n);
assert(isequal(xk, x_ref), 'Final iterate differs for %s', label);
assert(isequal(fk, f_ref), 'Final objective differs for %s', label);
assert(isequal(gradfk_norm, gnorm_ref), 'Gradient norm differs for %s', label);
assert(isequal(k, k_ref), 'Iteration count differs for %s', label);
assert(isequal(btseq, bt_ref), 'Backtracking history differs for %s', label);
assert(isequaln(q_exp, q_ref), 'Experimental order differs for %s', label);
if diagonal_problem || n == 2
    assert(isequal(xseq, path_ref), 'Stored trajectory differs for %s', label);
else
    assert(isequal(xseq, []), 'Expected an empty unified trajectory for %s', label);
end
if diagonal_problem
    assert(isequal(q_note, note_ref), 'Order diagnostic differs for %s', label);
else
    assert(gradient_calls == k_ref + 1, 'Incomplete iterate comparison for %s', label);
end
fprintf('modnewton_backtrack: %s passed (%d steps, q = %.6g)\n', label, k, q_exp);

    function g = check_iterate(x)
        % The first gradient is evaluated at x0, then one per accepted step
        if gradient_calls == 0
            assert(isequal(x, x0), 'Initial point differs for %s, n = %d', problem, n);
        else
            assert(gradient_calls <= k_ref, 'Extra step for %s, n = %d', problem, n);
            assert(isequal(x, path_ref(:, gradient_calls)), ...
                   'Iterate %d differs for %s, n = %d', gradient_calls, problem, n);
        end
        gradient_calls = gradient_calls + 1;
        g = gradf(x);
    end
end

function q_ref = reference_order(x0, path_ref)
% Use Matteo's original estimator on the last four iterates
% If the last estimate is undefined, recover the most recent finite value
q_ref = NaN;
for k = size(path_ref, 2):-1:3
    if k == 3
        points = [x0, path_ref(:, 1:3)];
    else
        points = path_ref(:, k-3:k);
    end
    q = expconv_xk(points);
    if isreal(q) && isfinite(q)
        q_ref = q;
        return
    end
end
end
