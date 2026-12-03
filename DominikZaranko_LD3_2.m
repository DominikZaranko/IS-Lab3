radialNeurons = 2;

y = @(x) ((1 + 0.6 * sin(2 * pi * x / 0.7)) + 0.3 * sin(2 * pi * x)) / 2;
eta = 0.005;
eta2 = 0.0005;

c = [0.15; 0.8];
r = [0.1; 0.1];

W2 = randn(radialNeurons, 1);
b2 = randn(1, 1);

phi = @(x,c,r) exp(-(x-c)^2/(2 * r^2));

%% Training
y1 = zeros(radialNeurons, 1);
for i = 1:400000
    for x = 0.1:1/22:1

        for k = 1:radialNeurons
            y1(k) = phi(x, c(k), r(k));
        end

        yHat = W2.' * y1 + b2;
        e = yHat - y(x);

        % 2xRBF -> 1xOutput weights
        W2 = W2 - eta * e * y1;
        b2 = b2 - eta * e;
        
        % Update radius and center
        c = c - eta2 .* e .* y1 .* W2 .* (x - c) ./ (r.^2);
        r = max(...
            1e-6, ...
            r - eta2 .* e .* y1 .* W2 .* (x - c).^2 ./ (r.^3) ...
        );
    end
    fprintf("%f%%\n",i/400000*100)
end

%% Inference
x = linspace(0, 1, 200);
yHat = zeros(numel(x), 1);
for idx = 1:numel(x)
        for k = 1:radialNeurons
            y1(k) = phi(x(idx), c(k), r(k));
        end
        yHat(idx) = W2' * y1 + b2;
end

figure
plot(x, y(x), 'k-', 'LineWidth', 1.5)
hold on
plot(x, yHat, 'r--', 'LineWidth', 1.5)
grid on
xlabel('x')
ylabel('y')
legend('Target', 'RBF approximation', 'Location', 'best')
title('RBF Network Training Result')
