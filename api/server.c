#include<stdio.h>
#include<stdlib.h>
#include<string.h>
#include<unistd.h>
#include<arpa/inet.h>

int main(){
    int sockfd;
    struct sockaddr_in server,client;
    socklen_t len= sizeof(client);
    char buffer[100];
    float a,b,result;
    int choice;
    
    sockfd = socket(AF_INET, SOCK_DGRAM,0);
    
    server.sin_family = AF_INET;
    server.sin_port = htons(8080);
    server.sin_addr.s_addr = INADDR_ANY;

    bind(sockfd,(struct sockaddr*)&server, sizeof(server));
    while(1){
        recvfrom(sockfd, buffer, sizeof(buffer),0,(struct sockaddr*)&client,&len);
        sscanf(buffer,"%f %f %d",&a,&b,&choice) ;
        switch (choice){
            case 1: result = a+b;
                    break;
            case 2: result = a-b;
                    break;
            case 3: result = a*b;
                    break;   
            case 4:
                if(b==0){
                        strcpy(buffer,"Division by zero is invalid");
                        sendto(sockfd,buffer,sizeof(buffer),0,(struct sockaddr*)&client,len);
                        continue;
                    }

                result = a/b;
                    break;    
            default:
                strcpy(buffer,"Invalid choice");
                sendto(sockfd,buffer,sizeof(buffer),0,(struct sockaddr*)&client,len);
                continue;
        }
        sprintf(buffer,"%.2f",result);
        sendto(sockfd,buffer,sizeof(buffer),0,(struct sockaddr*)&client,len);

    }
    close(sockfd);
    return 0;
}