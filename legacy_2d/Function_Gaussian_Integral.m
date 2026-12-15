function Int = Function_Gaussian_Integral(Func , var , order)
%Int = Function_Gaussian_Integral(Func , var , order)
%變數是從-1到1積分,基本上只用於平面應力算K矩陣用
switch order
    case 1
        Int = 2*subs(Func , var ,0);
    case 2
        Int = subs(Func , var , (-1/sqrt(3))) + subs(Func , var , (1/sqrt(3)));
    case 3
        Int = 5/9*subs(Func , var , (-sqrt(3/5))) + 8/9*subs(Func , var , 0) + ...
            5/9*subs(Func , var , (sqrt(3/5)));
    case 4
        w14 = 1/2-1/6*sqrt(5/6);
        w24 = 1/2+1/6*sqrt(5/6);
        w34 = w24;
        w44 = w14;
        ksi14 = -sqrt((3+2*sqrt(6/5))/7);
        ksi24 = -sqrt((3-2*sqrt(6/5))/7);
        ksi34 = -ksi24;
        ksi44 = -ksi14;
        Int = w14*subs(Func , var ,  ksi14) + w24*subs(Func , var , ksi24) + ...
            w34*subs(Func , var , ksi34) + w44*subs(Func , var , ksi44);
    otherwise
        disp('order need to be integrat');
end