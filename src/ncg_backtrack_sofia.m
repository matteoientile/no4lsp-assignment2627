function [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note] = ...
    ncg_backtrack_sofia(x0, f, gradf, kmax, tolgrad, c1, rho, btmax, type, alpha0)
% Nonlinear Conjugate Gradient with Armijo Backtracking
% type = "FR" uses Fletcher-Reeves, while type = "PR" uses Polak-Ribiere

if nargin < 10 || isempty(alpha0)  
    alpha0 = 1; % use alpha0 = 1 if not specified
end

type = upper(string(type));  % normalize the method type input
if type ~= "FR" && type ~= "PR"
    error('Invalid method type: use "FR" or "PR"');  % validate type before starting
end

xk = x0(:);
n = numel(xk);
fk = f(xk);
gradfk = gradf(xk);
gradfk_norm = norm(gradfk);
k = 0;
pk = -gradfk;  % steepest descent at the initial point

% xseq stores accepted iterates (excluding x0) for the 2-D plot and is empty otherwise
if n == 2
    xseq = zeros(n, kmax);
else
    xseq = [];
end
btseq = zeros(1, kmax);
step_norms = nan(1, 3);  % oldest to newest, including the step from x0

% Stop when the gradient norm meets the tolerance or kmax steps are accepted
while gradfk_norm > tolgrad && k < kmax
    gradfk_pk = gradfk' * pk;  % initial slope along the FR or PR direction
    alphak = alpha0;
    armijo_satisfied = false;
    for j = 0:btmax
        if alphak <= 1e-12
            break
        end
        x_trial = xk + alphak * pk;
        fk_new = f(x_trial);
        
        % Armijo accepts sufficient decrease relative to the initial slope
        if fk_new <= fk + c1 * alphak * gradfk_pk
            armijo_satisfied = true;
            break
        end
        if j < btmax
            alphak = rho * alphak;  % try a shorter step along the same direction
        end
    end
    if ~armijo_satisfied
        fprintf('Backtracking stopped at iteration %d (alpha = %.3e, reductions = %d, gTp = %.3e)\n', ...
            k, alphak, j, gradfk_pk);
        break
    end
    
    % Measure the displacement between the actual floating-point iterates.
    step_norms = [step_norms(2:3), norm(x_trial - xk)];
    xk = x_trial;
    fk = fk_new;  % reuse the accepted function value
    gradfk_old = gradfk;  % save the previous gradient
    gradfk = gradf(xk);  % evaluate the gradient at the new point
    gradfk_norm = norm(gradfk);  % update the stopping criterion
    denominator = gradfk_old' * gradfk_old;  % squared norm of the old gradient
    
    % FR uses the ratio of squared gradient norms, PR uses the gradient change
    if type == "FR"
        betak = (gradfk' * gradfk) / denominator; % Fletcher-Reeves coefficient
    else
        betak = (gradfk' * (gradfk - gradfk_old)) / denominator; % Polak-Ribiere coefficient
    end
    pk = -gradfk + betak * pk;   % update the conjugate gradient direction

    k = k + 1;  % count the accepted iteration
    btseq(k) = j;  % store the backtracking reductions
    if n == 2
        xseq(:, k) = xk;  % store the accepted iterate for the 2-D plot
    end
end
btseq = btseq(1:k);  % keep only the completed iterations
if n == 2
    xseq = xseq(:, 1:k);  % remove unused trajectory columns
end

% q = log(s3/s2) / log(s2/s1), where s1, s2, s3 are accepted step norms
q_exp = NaN;
q_note = "";
if k < 3
    q_note = "fewer than three accepted steps";
elseif any(~isfinite(step_norms))
    q_note = "a step norm is not finite";
elseif any(step_norms == 0)
    q_note = "a step norm is zero";
else
    log_ratios = diff(log(step_norms));  % log(b) - log(a) avoids overflow in b/a
    if log_ratios(1) == 0
        q_note = "the first two step norms have equal logarithms";
    else
        q_exp = log_ratios(2) / log_ratios(1);
    end
end
end