function [q_exp, q_note, qseq] = rate_of_convergence(stepseq)
% Rate of convergence from the norms of consecutive displacements

k = length(stepseq);  % number of accepted steps
q_exp = NaN;  % the final estimate is unavailable until it can be computed
q_note = "";  % explanation when the final estimate is unavailable
qseq = [];  % no estimates can be formed until three steps are available

% Three displacements, obtained from four iterates, are needed for one estimate
if k < 3
    q_note = "Fewer than three accepted steps";
    return  % return the initialized outputs without entering the loop
end

% There are k - 2 consecutive groups of three step norms
qseq = NaN(1, k - 2);  % entries remain undefined when a group cannot be used
for j = 3:k

    % Select three consecutive step norms, from oldest to newest
    s1 = stepseq(j - 2);
    s2 = stepseq(j - 1);
    s3 = stepseq(j);

    % Positive, finite norms are required before taking ratios and logarithms
    if s1 > 0 && s2 > 0 && s3 > 0 && all(isfinite([s1, s2, s3]))
        numerator = log(s3 / s2);  % logarithm of the more recent ratio
        denominator = log(s2 / s1);  % logarithm of the preceding ratio

        % Reject non-finite logarithms and division by zero
        % A zero denominator occurs when the first ratio has logarithm zero
        if isfinite(numerator) && isfinite(denominator) && abs(denominator) > 0
            q_trial = numerator / denominator;  % estimate for the current group

            % Store only a finite result, leaving NaN otherwise
            if isfinite(q_trial)
                qseq(j - 2) = q_trial;  % j = 3 gives the first entry of qseq
            end
        end
    end
end

% Use only the estimate from the last three accepted steps
q_exp = qseq(end);
if isfinite(q_exp) == false
    q_note = "Order not computable from the last three steps";
end
end
