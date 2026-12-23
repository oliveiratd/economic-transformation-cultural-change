%% Replication code
%
clear
close all
%
%% Unique vs multiple equilibria
%
figure(1);
%
% Parameter values
beta=0.9; g=0;
% Equilibrium conditions
x0=-1:0.01:1;
x1=tanh(beta*x0+g);
x2=x0;
%
subplot(2,2,1),
plot(x0,x1,'k','LineWidth',1.5), hold on
plot(x0,x2,'k--','LineWidth',1.5), hold on
title('$\beta=0.9 \quad \gamma y_t=0$','Interpreter','LaTex','FontSize',16,'rotation',0)
xlabel('$x_{t-1}$','Interpreter','LaTex','FontSize',16,'rotation',0);
ylabel('$x_{t}$','Interpreter','LaTex','FontSize',16,'rotation',0);
ylim([-1 1]);
axis square;
grid
%
% Parameter values
beta=1.2; g=0;
% Equilibrium conditions
x0=-1:0.01:1;
x1=tanh(beta*x0+g);
x2=x0;
%
subplot(2,2,2),
plot(x0,x1,'k','LineWidth',1.5), hold on
plot(x0,x2,'k--','LineWidth',1.5), hold on
title('$\beta=1.2 \quad \gamma y_t=0$','Interpreter','LaTex','FontSize',16,'rotation',0)
xlabel('$x_{t-1}$','Interpreter','LaTex','FontSize',16,'rotation',0);
ylabel('$x_{t}$','Interpreter','LaTex','FontSize',16,'rotation',0);
ylim([-1 1]);
axis square;
grid
%
% Parameter values
beta=0.9; g=0.125;
% Equilibrium conditions
x0=-1:0.01:1;
x1=tanh(beta*x0+g);
x2=x0;
%
subplot(2,2,3),
plot(x0,x1,'k','LineWidth',1.5), hold on
plot(x0,x2,'k--','LineWidth',1.5), hold on
title('$\beta=0.9 \quad \gamma y_t=0.125$','Interpreter','LaTex','FontSize',16,'rotation',0)
xlabel('$x_{t-1}$','Interpreter','LaTex','FontSize',16,'rotation',0);
ylabel('$x_{t}$','Interpreter','LaTex','FontSize',16,'rotation',0);
ylim([-1 1]);
axis square;
grid
%
% Parameter values
beta=1.2; g=0.125;
% Equilibrium conditions
x0=-1:0.01:1;
x1=tanh(beta*x0+g);
x2=x0;
%
subplot(2,2,4),
plot(x0,x1,'k','LineWidth',1.5), hold on
plot(x0,x2,'k--','LineWidth',1.5), hold on
title('$\beta=1.2 \quad \gamma y_t=0.125$','Interpreter','LaTex','FontSize',16,'rotation',0)
xlabel('$x_{t-1}$','Interpreter','LaTex','FontSize',16,'rotation',0);
ylabel('$x_{t}$','Interpreter','LaTex','FontSize',16,'rotation',0);
ylim([-1 1]);
axis square;
grid
%
%% 1-dimensional map
% Monte Carlo
%
% Parameter values
%
alpha = 0.5; beta=1.11; gamma=0.00001;
%
T=200;
%
y = readmatrix('mydata.csv');
y = y(1:T,10);
y   = fillmissing(y,'linear','EndValues','nearest');
%
Tot = 1000;
Hx  = zeros(T,Tot);

for r = 1:Tot

    % Reinitialize state
    x = zeros(1,T);
    x(1) = -0.3;

    % Draw full shock path
    sigma = 0.1;
    shock = sigma*randn(1,T);

    for t = 1:T
        x(t+1) = alpha*x(t)+(1-alpha)*tanh(beta*x(t) + gamma*y(t) + shock(t));
        Hx(t,r) = x(t);
    end
end
%
%
Hx_med = median(Hx,2);
Hx_p10 = prctile(Hx,10,2);
Hx_p90 = prctile(Hx,90,2);
%
figure(2);
%
plot(Hx_med(1:200),'-','MarkerSize',2.5,'Color',[0 0.4470 0.7410], 'LineWidth', 1.25), hold on
plot(Hx_p10(1:200),'LineStyle','--','Color',[0.8500 0.3250 0.0980], 'LineWidth', 1.25)
plot(Hx_p90(1:200),'LineStyle','--','Color',[0.8500 0.3250 0.0980], 'LineWidth', 1.25)
yline(0, 'k-.', 'LineWidth', 1.5), hold on
xlabel('\fontsize{15}\fontname{Times New Roman}\it t','rotation',0);
xticks(linspace(1,200,5))
xticklabels(linspace(1700,1900,5))
ylabel('$x$','Interpreter','latex','rotation',0,'FontSize', 18)
ylim([-1 1]);
grid
%
%% 1-dimensional map
% Selected stochastic seed
%
% Parameter values
%
alpha = 0.5; beta=1.11; gamma=0.00001;
%
T=200;
%
y = readmatrix('mydata.csv');
y = y(1:T,10);
y   = fillmissing(y,'linear','EndValues','nearest');
%
x_data = readmatrix('mydata.csv');
x_data = x_data(1:T,23);
x_data   = fillmissing(x_data,'linear','EndValues','nearest');
x_smooth = smooth(x_data, 0.1, 'loess'); % 0.1 = 10% of data per window
%
x=zeros(1,T);
x(1)=-0.3;
%
rng(3);                % Set a fixed seed for reproducibility
rngState = rng;           % Save RNG state
sigma = 0.1;
shock = sigma * randn(1,T);    % Generate shock
%
   for t=1:T
  
   x(t+1)=alpha.*x(t)+(1-alpha).*tanh(beta.*x(t)+gamma.*y(t)+shock(t));

   end
%
figure(3);
%
subplot(1,2,1)
plot(x(1:200),'-','MarkerSize',2.5,'Color',[0 0.4470 0.7410], 'LineWidth', 1.25), hold on
yline(0, 'k-.', 'LineWidth', 1.5), hold on
xlabel('\fontsize{15}\fontname{Times New Roman}\it t','rotation',0);
xticks(linspace(1,200,5))
xticklabels(linspace(1700,1900,5))
ylabel('$x$','Interpreter','latex','rotation',90,'FontSize', 14)
ylim([-1 1]);
grid
%
subplot(1,2,2)
plot(x_smooth,'-','MarkerSize',2.5,'Color',[0 0.4470 0.7410], 'LineWidth', 1.25), hold on
yline(0, 'k-.', 'LineWidth', 1.5), hold on
xlabel('\fontsize{15}\fontname{Times New Roman}\it t','rotation',0);
xticks(linspace(1,200,5))
xticklabels(linspace(1700,1900,5))
ylabel('$x$','Interpreter','latex','rotation',90,'FontSize', 14)
ylim([-1 1]);
grid