function pgmm_matlab_fixture(repository, output)
% Capture unmodified upstream PGMM on bounded quadratic and quartic oracles.
cd(repository);
addpath(repository);
start = [0.8; 0.15; 0.65];
Q = [14 1.5 2; 1.5 2 -1; 2 -1 4];
target = [0.3; 0.9; 1.1];
projection = @(n, x) deal(min(max(x, 0), 1), 0);
experiments = struct();
for kind = [0 1]
    f = @(n, x) deal(0.5 * (x-target)' * Q * (x-target) + kind * 4 * x(1)^4, 0);
    g = @(n, x) deal(Q*(x-target) + kind * [16*x(1)^3; 0; 0], 0);
    points = zeros(9, 8);
    for k = 0:8
        [x, obj, normpg, steps, values, grads, ~, inform] = ...
            pgmm(3, start, 0, k, 10000, 0, true, f, g, projection);
        assert(inform == 0 && steps == k);
        points(k+1,:) = [x',obj,normpg,steps,values,grads];
    end
    experiments.(sprintf('kind%d',kind)) = points;
end
out = fopen(output,'w');
assert(out >= 0);
fprintf(out, '%s\n',jsonencode(experiments, 'PrettyPrint', true));
fclose(out);
end
