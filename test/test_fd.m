function results = test_fd()
% Point 4 with the suggested starts and the three allowed steps
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'src'));
folder = fullfile(root,'test_results');
if ~isfolder(folder)
    mkdir(folder)
end

h = [1e-4 1e-8 1e-12];
% Columns are the gradient step and the Hessian step
pairs = [repmat(h(:),3,1), repelem(h(:),3)];
choices = {[NaN(3,1),h(:)], pairs, [h(:),NaN(3,1)]};
methods = ["Modified Newton","Modified Newton","NCG"];
row = 0;

for problem = ["Diagonal","Non-diagonal"]
    for n = [2 1000 100000]
        x0 = ones(n,1);
        if problem == "Non-diagonal"
            x0 = -x0;
        end
        for c = 1:3
            steps = choices{c};
            first = row + 1;
            for j = 1:size(steps,1)
                row = row + 1;
                trial = run_case(problem,x0,methods(c),steps(j,1),steps(j,2));
                trial.Selected = false;
                runs(row) = trial;
                % Stop at the first successful diagonal configuration
                if problem == "Diagonal" && trial.BothChecks
                    break
                end
            end

            % Retain the report choice when it passes both checks
            idx = first:row;
            preferred = 1;
            if problem == "Non-diagonal"
                % hH = 1e-8, then (hg,hH) = (1e-12,1e-4)
                % NCG uses 1e-12 at n = 1000 and 1e-8 otherwise
                priority = [2, 3, 2 + (n == 1000)];
                preferred = priority(c);
            end
            chosen = idx(preferred);
            passed = idx([runs(idx).BothChecks]);
            if ~runs(chosen).BothChecks && ~isempty(passed)
                chosen = passed(1);
            elseif isempty(passed)
                stopped = idx([runs(idx).Converged]);
                if ~runs(chosen).Converged && ~isempty(stopped)
                    chosen = stopped(1);
                end
                warning('No step passed both checks for %s, n=%d, case %d', ...
                    problem,n,c)
            end
            runs(chosen).Selected = true;
        end
    end
end

results = struct2table(runs);
assert(sum(results.Selected)==18)
writetable(results,fullfile(folder,'fd_results.txt'),'Delimiter','\t')
disp(results(results.Selected,{'Problem','Method','n','hGrad','hHess', ...
    'GradNorm','ExactGradNorm','Iterations','Converged','BothChecks'}))
end
