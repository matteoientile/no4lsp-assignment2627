function results = test_random()
% Point 5 uses the selected steps from Point 4 without further tuning
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'src'));
folder = fullfile(root,'test_results');
exact = readtable(fullfile(folder,'ncg_modnewton_results.txt'), ...
    'Delimiter','\t','TextType','string');
fd = readtable(fullfile(folder,'fd_results.txt'), ...
    'Delimiter','\t','TextType','string');
fd = fd(fd.Selected == 1,:);
previous = rng;
restore = onCleanup(@() rng(previous));
row = 0;

for problem = ["Diagonal","Non-diagonal"]
    % Preserve the sequence used by the two original scripts
    rng(357948,'twister')
    for n = [2 1000 100000]
        xbar = ones(n,1);
        if problem == "Non-diagonal"
            xbar = -xbar;
        end

        % Recompute the best exact solution from the Point 3 log
        T = exact(exact.Problem==problem & exact.n==n,:);
        assert(height(T)==2 && numel(unique(T.Method))==2)
        T = T(T.Converged==1 & T.GradNorm<=T.Tolgrad,:);
        % Check positive curvature at each candidate in increasing gradient order
        T = sortrows(T,'GradNorm');
        found = false;
        for j = 1:height(T)
            reference = T.Method(j);
            solver = "Modified Newton";
            if startsWith(reference,"NCG")
                solver = "NCG";
            end
            [ref,xhat] = run_case(problem,xbar,solver,NaN,NaN);
            assert(ref.Converged && ref.Method==reference, ...
                'Check the exact reference against Point 3')
            if problem == "Diagonal"
                found = all(diag(hessf_diag(xhat,4)) > 0);
            else
                [~,status] = chol(hessf_nondiag(xhat));
                found = status==0;
            end
            if found
                break
            end
        end
        if ~found
            v = randn(n,1);
            xhat = xbar + v/norm(v);
            reference = "Unit vector";
        end

        % The scalar multiplying the identity is the variance
        sigma = sqrt(norm(xbar-xhat)/3);
        x0 = xbar + sigma*randn(n,1);
        S = fd(fd.Problem==problem & fd.n==n,:);
        assert(height(S)==3 && S.Hessian(1)=="FD" && ...
            S.Gradient(1)=="exact" && S.Gradient(2)=="FD" && ...
            S.Hessian(2)=="FD" && S.Hessian(3)=="unused")
        steps = [NaN(2,2); S.hGrad, S.hHess];
        methods = ["Modified Newton","NCG","Modified Newton", ...
            "Modified Newton","NCG"];

        % A single exact NCG run covers both exact-gradient rows
        for c = 1:5
            r = run_case(problem,x0,methods(c),steps(c,1),steps(c,2));
            r.Reference = reference;
            r.Sigma = sigma;
            r.StartDist = norm(x0-xbar);
            r.Start1 = x0(1);
            r.Start2 = x0(2);
            row = row + 1;
            runs(row) = r;
        end
    end
end

results = struct2table(runs);
assert(height(results)==30)
writetable(results,fullfile(folder,'random_results.txt'),'Delimiter','\t')
disp(results(:,{'Problem','Method','n','Iterations','GradNorm', ...
    'ExactGradNorm','Converged','BothChecks','Sigma'}))
end
