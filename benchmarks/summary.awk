{for(i=0;i<5;i++){s[i]+=$(2+3*i);e[i]+=$(3+3*i);d[i]+=$(4+3*i)};n++;if($11<$2)a++;if($11<$8)b++}
END{r=n*2097152;split("fast balanced small fz3d fz3d-avx2",q," ");for(i=0;i<5;i++)printf "%-10s %.2f%% enc %.1f dec %.1f\n",q[i+1],100*s[i]/r,r/e[i]/1e3,r/d[i]/1e3;printf "vs fast %.2f%% small %.2f%% smaller-on %d %d of %d\n",100*(1-s[3]/s[0]),100*(1-s[3]/s[2]),a,b,n}
